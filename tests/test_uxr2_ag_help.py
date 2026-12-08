"""Every argparse help page of the commands below has one form: "Usage:",
"Options:", "Examples:" on a command's own page, short placeholders (never
the echo of an option's name, ``--cif-dir CIF_DIR``), and no line over 79
columns at COLUMNS=80. A choice flag whose set would pass 79 columns names a
word and lists the set on a "Choices:" line made from the parser's choices.
"""
import argparse
import os
import re
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

from mace.utils import helpfmt

MACE_CLI = REPO_ROOT / "mace_cli"

# a command's own page (it ends with Examples:) and the pages of its subcommands
COMMANDS = ("convert", "opt2d12", "opt2d3", "opt2cif", "ions", "completion", "next", "codes", "update",
            "examples", "mcp", "animate", "slice", "tau", "qe", "site")
SUBPAGES = ("convert --code qe", "convert --code lammps", "examples list", "examples hydrate", "examples copy",
            "examples path", "tau estimate", "tau strain", "tau fit", "qe pseudo", "qe pseudo list",
            "qe pseudo cite", "qe pseudo unpack", "qe pseudo install", "calc list", "calc setup", "calc sp",
            "calc opt", "calc freq", "calc md", "calc charges", "mlip list", "mlip setup", "mlip fetch")

_PAGES = {}


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env["COLUMNS"] = "80"
    env.update(extra)
    return env


def _mace(*argv, cwd):
    return subprocess.run([sys.executable, str(MACE_CLI), *argv], env=_env(), cwd=str(cwd),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)


def _page(words, tmp_path_factory):
    if words not in _PAGES:
        r = _mace(*words.split(), "--help", cwd=tmp_path_factory.mktemp("help"))
        assert r.returncode == 0, (words, r.stdout[-1500:], r.stderr[-1500:])
        _PAGES[words] = r.stdout
    return _PAGES[words]


def _rows(text):
    """{flag: its option row (the flag line and the help lines under it)}."""
    rows, flag = {}, None
    for line in text.splitlines():
        m = re.match(r"^  (-{1,2}[\w-]+)", line)
        if m:
            flag = m.group(1)
            rows[flag] = [line]
        elif flag and line.startswith("    "):
            rows[flag].append(line)
        else:
            flag = None
    return {k: "\n".join(v) for k, v in rows.items()}


@pytest.mark.parametrize("words", COMMANDS + SUBPAGES)
def test_the_page_has_the_form(words, tmp_path_factory):
    text = _page(words, tmp_path_factory)
    lines = text.splitlines()
    assert lines[0].startswith("Usage: mace %s" % words.split(" --code")[0]), lines[0]
    assert not any(ln.startswith(("usage:", "options:", "examples:", "positional arguments:"))
                   for ln in lines), text
    assert "Options:" in lines, text
    over = [ln for ln in lines if len(ln) > 79]
    assert over == [], over
    if words in COMMANDS:
        assert "Examples:" in lines, text


@pytest.mark.parametrize("words", COMMANDS + SUBPAGES)
def test_no_placeholder_echoes_the_option_name(words, tmp_path_factory):
    text = _page(words, tmp_path_factory)
    echoes = []
    for flag, meta in re.findall(r"(?<![\w-])(--[a-z0-9]+(?:-[a-z0-9]+)+) ([A-Z][A-Z0-9_.]*)\b", text):
        if "." in meta or meta == flag[2:].upper().replace("-", "_"):
            echoes.append("%s %s" % (flag, meta))
    assert echoes == [], sorted(set(echoes))


@pytest.mark.parametrize("words, flag, choices", [
    ("opt2d12", "--opt-type", ("FULLOPTG", "ATOMONLY", "CELLONLY", "ITATOCEL", "CVOLOPT", "INTREDUN")),
    ("convert --code lammps", "--min-tier", None),
    ("convert --code qe", "--method-functional", None),
])
def test_a_wide_choice_set_is_listed_once_from_the_parser(words, flag, choices, tmp_path_factory):
    row = _rows(_page(words, tmp_path_factory))[flag]
    if choices is None:
        choices = _choices_of(words, flag)
    assert "{" not in row.splitlines()[0], row
    listed = " ".join(row.split("Choices:", 1)[1].split()).rstrip(".").split(", ")
    assert listed == [str(c) for c in choices], row


def _generated(code):
    """``mace convert --code <code>``'s parser for its default calculation type, and its specs."""
    from mace import codes
    from mace.codes import cli as code_cli
    backend = codes.get(code)
    kinds = code_cli._calc_types(backend)
    calc = code_cli.DEFAULT_CALC if code_cli.DEFAULT_CALC in kinds else kinds[0]
    parser, found, _ = code_cli._parser(code, backend, calc, code_cli._method_class(backend))
    return parser, found


def _choices_of(words, flag):
    """The choices the generated parser of ``words`` has for ``flag`` (a static choice spec's choices)."""
    parser, found = _generated(words.split()[-1])
    action = next(a for a in parser._actions if flag in a.option_strings)
    if action.choices is not None:
        return list(action.choices)
    return list(next(s for s in found if s.key == action.dest).choices)


def test_every_wide_choice_flag_of_the_generated_pages_lists_its_set():
    from mace.codes import schema
    seen = 0
    for code in ("qe", "lammps"):
        parser, found = _generated(code)
        rows = _rows(parser.format_help())
        for spec in found:
            kinds = ("choice", "dynamic_choice")
            row = rows.get(schema._flag(spec)) if spec.type in kinds and not spec.grayed_reason else None
            if row is None or "Choices:" not in row:
                continue
            seen += 1
            listed = " ".join(row.split("Choices:", 1)[1].split()).rstrip(".").split(", ")
            values = spec.choices if spec.type == "choice" else schema._listed_values(spec, code)
            assert listed == [str(c) for c in values], (code, row)
    assert seen, "no generated choice flag lists its set"


def test_a_bad_choice_is_still_refused_with_the_set(tmp_path):
    r = _mace("opt2d12", "--opt-type", "BOGUS", cwd=tmp_path)
    assert r.returncode == 2, r.stderr
    assert "invalid choice: 'BOGUS'" in r.stderr and "INTREDUN" in r.stderr.splitlines()[-1], r.stderr


def _form(**kw):
    p = argparse.ArgumentParser(prog="mace demo", formatter_class=helpfmt.MaceHelpFormatter)
    p.add_argument("--kind", choices=("alpha", "beta", "gamma"), metavar="KIND",
                   help=helpfmt.choices_help("the kind of the thing that is made here, one of a few", ("alpha",
                                                                                                    "beta", "gamma")),
                   **kw)
    p.add_argument("--note", help="a sentence that names Choices: in the middle and goes on past one line of "
                                  "the page's help column")
    return p.format_help()


def test_the_choices_line_stands_on_its_own_lines():
    rows = _rows(_form())
    lines = rows["--kind"].splitlines()
    assert lines[-1].strip() == "Choices: alpha, beta, gamma.", lines
    assert lines[-2].strip().endswith("a few"), lines


def test_a_default_goes_before_the_choices_line():
    lines = _rows(_form(default="beta"))["--kind"].splitlines()
    assert lines[-1].strip() == "Choices: alpha, beta, gamma.", lines
    assert "(default: beta)" in " ".join(" ".join(lines[:-1]).split()), lines


def test_choices_in_mid_sentence_is_not_split():
    row = _rows(_form())["--note"]
    assert not any(ln.strip().startswith("Choices:") for ln in row.splitlines()), row
    assert "names Choices: in the middle" in " ".join(row.split()), row


class _Before(helpfmt.MaceHelpFormatter):
    """The formatter as it was before the "Choices:" line."""

    def _split_lines(self, text, width):
        return argparse.HelpFormatter._split_lines(self, text, width)


def test_a_page_without_a_choices_line_is_unchanged():
    def build(form):
        p = argparse.ArgumentParser(prog="mace demo", formatter_class=form, description="A demo page.")
        p.add_argument("--size", default="800x600", metavar="WxH", help="width x height in pixels")
        p.add_argument("--fps", type=float, default=20.0, help="frames per second (default 20)")
        p.add_argument("--style", choices=("ball", "space"), help="balls and sticks or space-filling spheres")
        return p.format_help()
    assert build(helpfmt.MaceHelpFormatter) == build(_Before)


# the pages of build, cluster, defects, analyze and the GUI's standard-library tools
PAGES_2 = ("build list", "build save", "build show", "build rebuild", "build jobs", "build class", "build class list",
           "build class show", "build class save", "build class apply", "build setup", "build run",
           "cluster overview", "cluster nodes", "cluster fit", "cluster reservations", "cluster quota",
           "cluster files", "cluster limits", "cluster job", "cluster estimate", "cluster devnodes",
           "defects build", "defects potc", "defects analyze",
           "analyze porosity", "analyze pxrd", "analyze peaks", "analyze index", "analyze refine",
           "analyze topology", "analyze rcsr", "analyze polyhedra", "analyze symmetry", "analyze bonds",
           "analyze morphology", "analyze planes", "analyze zeopp", "analyze elastic", "analyze phonopy",
           "gui connect", "gui login-url", "gui diagnostics", "gui --slurm")


def _over(text):
    # `mace gui connect` names its profile file, a path of this computer, as one word: it can be any length
    return [ln for ln in text.splitlines() if len(ln) > 79
            and not (" " not in ln.strip() and ln.strip().endswith("connect.toml"))]


def _form_2(words, text):
    lines = text.splitlines()
    assert lines[0].startswith("Usage: mace " + words), lines[0]
    assert not any(ln.startswith(("usage:", "options:", "examples:", "positional arguments:"))
                   for ln in lines), text
    assert "Options:" in lines, text
    assert _over(text) == [], _over(text)
    echoes = ["%s %s" % m for m in re.findall(r"(?<![\w-])(--[a-z0-9]+(?:-[a-z0-9]+)+) ([A-Z][A-Z0-9_.]*)\b", text)
              if m[1] == m[0][2:].upper().replace("-", "_")]
    assert echoes == [], sorted(set(echoes))
    if "Positional arguments:" in lines:
        for ln in lines[lines.index("Positional arguments:") + 1:]:
            if not ln.strip():
                break
            if ln.startswith("  ") and not ln.startswith("   "):
                word = ln.split()[0]
                assert not re.fullmatch(r"[a-z_]+", word), ln


@pytest.mark.parametrize("words", PAGES_2)
def test_the_page_of_a_tool_has_the_form(words, tmp_path_factory):
    _form_2(words, _page(words, tmp_path_factory))


def test_every_builder_kind_page_has_the_form(tmp_path):
    import json
    r = _mace("build", "list", "--all", "--json", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    kinds = [k["id"] for k in json.loads(r.stdout)["kinds"]]
    assert len(kinds) > 50, kinds
    bad = {}
    for kind in kinds:
        r = _mace("build", "run", kind, "--help", cwd=tmp_path)
        try:
            assert r.returncode == 0, r.stderr[-800:]
            _form_2("build run " + kind, r.stdout)
        except AssertionError as exc:
            bad[kind] = str(exc)[:400]
    assert bad == {}, bad


@pytest.mark.parametrize("flag", ["--fit", "--style"])
def test_a_wide_choice_set_of_analyze_elastic_is_listed_once(flag, tmp_path_factory):
    from mace.analysis import cli as analysis_cli
    sub = next(a for a in analysis_cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    choices = next(a for a in sub.choices["elastic"]._actions if flag in a.option_strings).choices
    text = _page("analyze elastic", tmp_path_factory)
    row = _rows(text)[flag]
    assert "{" not in row.splitlines()[0] and "{%s" % choices[0] not in text, row
    listed = " ".join(row.split("Choices:", 1)[1].split()).rstrip(".").split(", ")
    assert listed == [str(c) for c in choices], row


def test_the_examples_of_analyze_elastic_run_as_written(tmp_path_factory, tmp_path):
    """Each example (a continued line joined as the shell joins it) parses: a missing output is the only refusal."""
    text = _page("analyze elastic", tmp_path_factory)
    block = text.split("\nExamples:\n", 1)[1].split("\n\n", 1)[0]
    assert all(len(ln) <= 79 for ln in block.splitlines()), block
    examples = [ln.split("#")[0].split() for ln in block.replace("\\\n", "").splitlines()
                if ln.strip().startswith("mace ")]
    assert len(examples) == 9, block
    for words in examples:
        r = _mace(*words[1:], cwd=tmp_path)
        assert "usage:" not in r.stderr.lower() and "unrecognized" not in r.stderr, (words, r.stderr)


class _OneLayout(helpfmt.MaceHelpFormatter):
    """The formatter with argparse's usage layout only."""

    def _format_usage(self, usage, actions, groups, prefix):
        return argparse.HelpFormatter._format_usage(self, usage, actions, groups, prefix)


def _usage(parser, form, width=None):
    parser.formatter_class = lambda prog: form(prog, width=width)
    return parser.format_usage()


def test_a_usage_that_fits_is_unchanged():
    from mace.analysis import cli as analysis_cli
    from mace.builder import cli as builder_cli
    parsers = [analysis_cli.build_parser(), builder_cli.parser(), builder_cli._run_parser()]
    for p in list(parsers):
        for a in p._actions:
            if isinstance(a, argparse._SubParsersAction):
                parsers.extend(a.choices.values())
    for p in parsers:
        assert _usage(p, helpfmt.MaceHelpFormatter) == _usage(p, _OneLayout), p.prog


def test_a_part_too_wide_after_the_prog_goes_under_usage_in_order():
    """A real page (`mace build run`: a positional and two exclusive groups) given a long prog and a page too
    narrow for its widest part after it: the parts move under "Usage:", in argparse's order and brackets."""
    from mace.builder import cli as builder_cli
    p = builder_cli._run_parser()
    p.prog = "mace build run generate.pyxtal_molecular"
    before = _usage(p, _OneLayout, width=70)
    after = _usage(p, helpfmt.MaceHelpFormatter, width=70)
    assert max(map(len, before.splitlines())) > 70, before
    assert max(map(len, after.splitlines())) <= 70, after
    assert after.splitlines()[0] == "Usage: mace build run generate.pyxtal_molecular", after
    assert after.split() == _usage(p, _OneLayout, width=1000).split(), after
    assert "[--input PATH | --material ID]" in after and "[--interactive | --no-input]" in after, after
    assert after.rstrip().endswith("[KIND]"), after


def test_the_analyze_module_page_names_its_tools_with_a_word():
    """`python -m mace.analysis.cli --help` (the module's own page): TOOL, then one line per tool."""
    r = subprocess.run([sys.executable, "-m", "mace.analysis.cli", "--help"], env=_env(), cwd=str(REPO_ROOT),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "Usage: mace analyze [-h] TOOL ...", lines[0]
    assert _over(r.stdout) == [] and "{porosity" not in r.stdout, r.stdout
    from mace.analysis import cli as analysis_cli
    listed = [ln.split()[0] for ln in lines if re.match(r"^    [a-z]+(  |$)", ln)]
    assert sorted(listed) == sorted(analysis_cli.TOOLS) and len(listed) == len(set(listed)), listed


def test_a_usage_the_long_prog_layout_cannot_fit_stays_as_argparse_made_it():
    p = argparse.ArgumentParser(prog="mace build run generate.pyxtal_molecular")
    p.add_argument("--values", metavar="V" * 80)
    assert _usage(p, helpfmt.MaceHelpFormatter) == _usage(p, _OneLayout)


def _hyphen_breaks(text):
    """Lines that end inside a word at its hyphen ("comma-" then "separated")."""
    lines = text.splitlines()
    return [ln + " / " + nxt.strip() for ln, nxt in zip(lines, lines[1:])
            if re.search(r"[A-Za-z0-9]-$", ln) and re.match(r"^ +[A-Za-z0-9]", nxt)]


@pytest.mark.parametrize("words", COMMANDS + SUBPAGES + PAGES_2)
def test_no_word_is_split_at_its_hyphen(words, tmp_path_factory):
    assert _hyphen_breaks(_page(words, tmp_path_factory)) == []


def test_a_hyphenated_word_moves_whole_to_the_next_line():
    def page(form):
        p = argparse.ArgumentParser(prog="mace demo", formatter_class=lambda prog: form(prog, width=69))
        p.add_argument("--tier", choices=("loose", "standard", "tight", "very-tight"), metavar="TIER",
                       help=helpfmt.choices_help("how strict the check is, from the loose to the very-tight one",
                                                 ("loose", "standard", "tight", "very-tight")))
        p.add_argument("--sites", help="the hydrogens (or other atoms) where a group may go (the selection): "
                                       "atom numbers from 1, comma-separated")
        return p.format_help()
    assert _hyphen_breaks(page(_Before)) != [], page(_Before)
    text = page(helpfmt.MaceHelpFormatter)
    assert _hyphen_breaks(text) == [] and max(map(len, text.splitlines())) <= 69, text
    rows = _rows(text)
    assert "very-tight." in rows["--tier"].splitlines()[-1] and "comma-separated" in rows["--sites"], text
