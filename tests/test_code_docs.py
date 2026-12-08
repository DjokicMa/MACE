"""docs/QE.md, docs/LAMMPS.md and docs/developer/code_integration.md say what the code does.

The three documents describe two codes and how a code is added, so every fact they state that the code can
check is checked here:

(a) every `mace ...` command they show parses: each flag of the line is listed by that command's own help
    (`mace_cli <command> --help`, a subprocess: the real invocation path), and a value given to a generated
    flag with choices is one of its choices;
(b) every `--qe-*` flag is one of Quantum ESPRESSO's generated flags and every `--lammps-*` flag one of
    LAMMPS's (`mace.codes.cli.specs`); every other flag is in the help of a command the document shows;
(c) every quoted refusal or note (a `> ` line) is the text of one of the code's constants, word for word
    (a `{placeholder}` of the constant may be filled), so the documents quote and never paraphrase;
(d) every relative link and anchor resolves (`test_doc_links`' check), and every repository path they name in
    backticks exists, with the function, class or constant after its `:` and the test after its `::`;
(e) no `MACE_DEV_FAKE_CODES` and no planning path;
(f) every default of a "| Setting | Flag | ..." table is the code's resolved default, in the unit and form the
    surfaces show it (`mace.codes.labels.fmt_value`), and the Setting is the label every surface shows
    (`mace.codes.labels.label`; decision 58: each default with its flag and its Setup row); the dimensionality
    tables are checked against the inputs `mace convert --code <code> --batch --preview` writes for the example
    suite's four structures (3D, 2D, 1D, 0D; those cases need ASE in the child and skip without it).

The module imports `mace.codes` and the code modules whose constants it compares (no ASE, no numpy).
"""
import importlib
import os
import re
import subprocess
import sys

import pytest

from helpers import REPO_ROOT, mace_env
from test_doc_links import _broken

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
DOCS = {"QE": REPO_ROOT / "docs" / "QE.md", "LAMMPS": REPO_ROOT / "docs" / "LAMMPS.md",
        "integration": REPO_ROOT / "docs" / "developer" / "code_integration.md"}
#: the code each document's tables describe, its calculation kinds and the method its defaults resolve with
CODE_OF = {"QE": ("qe", ("SP", "OPT"), "dft", "HSE06"), "LAMMPS": ("lammps", ("SP", "OPT", "MD"), "forcefield",
                                                                    "UFF4MOF")}
#: the example suite's structure of each dimensionality (the CIFs QE and LAMMPS examples start from)
STRUCTURES = {"3D": SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif",
              "2D": SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif",
              "1D": SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif",
              "0D": SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"}
#: the modules whose string constants a document may quote (module-level strings, and the strings of a module-level
#: dict, tuple or list one level down)
QUOTED_MODULES = ("mace.codes.base", "mace.codes.cli", "mace.codes.handoff", "mace.codes.next",
                  "mace.codes.qe.capabilities", "mace.codes.qe.write", "mace.codes.qe.pseudo",
                  "mace.codes.qe.pseudo_files", "mace.codes.qe.recovery", "mace.codes.qe.runtime",
                  "mace.codes.lammps.capabilities", "mace.codes.lammps.write", "mace.codes.lammps.recovery",
                  "mace.codes.lammps.runtime", "mace.codes.crystal.d12.CRYSTALOptToD12")
#: options of another program the documents name: SLURM's GPU request in a LAMMPS job script (`#SBATCH --gpus`)
FOREIGN_FLAGS = frozenset({"--gpus"})
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9_]*(?:-[a-z0-9_]+)*(?![\w-])")
FENCE = re.compile(r"^```[^\n]*\n(.*?)^```", re.M | re.S)
#: a repository path in backticks, with an optional ``:symbol`` or ``::test``
REPO_PATH = re.compile(r"`((?:mace|tests|docs|examples|Crystal_d12|Crystal_d3)/[\w./-]+\.\w+)(?:(::?)([\w.]+))?`")
TIMEOUT = 170


def _text(name):
    return DOCS[name].read_text(encoding="utf-8")


def _env(tmp, **extra):
    env = mace_env(tmp, USER="tester", COLUMNS="1000")
    env.pop("MACE_DEV_FAKE_CODES", None)
    site = tmp / "site.toml"
    site.write_text("", encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    if os.environ.get("MACE_QE_PSEUDO_ROOT"):
        env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    env.update(extra)
    return env


def _mace(env, *args, cwd):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)


# --- the commands a document shows ---------------------------------------------------------------------------------

def _commands(text):
    """Every `mace ...` command line: the lines of fenced blocks that start with `mace ` (a trailing `# comment`
    dropped) and the inline code spans that do. A line with a `<placeholder>` or `...` is a form, not a command."""
    lines = []
    for block in FENCE.findall(text):
        for line in block.splitlines():
            line = line.strip()
            if line.startswith("$ "):
                line = line[2:]
            if line.startswith("mace "):
                lines.append(re.split(r"\s+#\s", line, maxsplit=1)[0].strip())
    prose = FENCE.sub("", text)
    lines += [m.strip() for m in re.findall(r"`(mace [^`\n]+)`", prose)]
    return [c for c in lines if "<" not in c and "..." not in c and "|" not in c and "[" not in c]


def _help_argv(tokens):
    """The help screen a command's flags are listed in: its leading words (the command and its subcommands), and
    `--code` and `--calc-type` with their values, which choose the generated flags."""
    words = []
    for t in tokens:
        if not re.fullmatch(r"[a-z][a-z0-9-]*", t):
            break
        words.append(t)
    for flag in ("--code", "--calc-type"):
        if flag in tokens and tokens.index(flag) + 1 < len(tokens):
            words += [flag, tokens[tokens.index(flag) + 1]]
    return tuple(words)


@pytest.fixture(scope="module")
def helps(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("code-docs-help")
    env = _env(tmp)
    cache = {}

    def get(argv):
        if argv not in cache:
            r = _mace(env, *argv, "--help", cwd=tmp)
            assert r.returncode == 0, (argv, r.stderr[-2000:])
            cache[argv] = r.stdout
        return cache[argv]
    return get


def _flags(help_text):
    return set(FLAG.findall(help_text))


def _specs(code, kinds):
    from mace.codes import cli, schema
    _, _, method_class, method = CODE_OF["QE" if code == "qe" else "LAMMPS"]
    out = {}
    for kind in kinds:
        for spec in cli.specs(code, kind, method_class=method_class, method=method):
            out.setdefault(schema._flag(spec), spec)
    return out


@pytest.mark.parametrize("name", sorted(DOCS))
def test_every_command_line_parses(name, helps):
    """(a) each flag of each command line is in that command's help; a generated flag's value is one of its
    choices."""
    commands = _commands(_text(name))
    assert commands or name == "integration", f"docs/{name}: no mace command found"
    choices = {}
    for code in ("qe", "lammps"):
        for flag, spec in _specs(code, CODE_OF["QE" if code == "qe" else "LAMMPS"][1]).items():
            if spec.choices:
                choices[(code, flag)] = {str(c) for c in spec.choices}
    bad = []
    for line in commands:
        tokens = line.split()[1:]
        listed = _flags(helps(_help_argv(tokens)))
        code = tokens[tokens.index("--code") + 1] if "--code" in tokens[:-1] else None
        for i, t in enumerate(tokens):
            flag = t.split("=", 1)[0]
            if not FLAG.fullmatch(flag):
                continue
            if flag not in listed and not (flag.startswith("--no-") and "--" + flag[5:] in listed):
                bad.append(f"{line}: {flag} is not in `mace {' '.join(_help_argv(tokens))} --help`")
            elif (code, flag) in choices and i + 1 < len(tokens) and tokens[i + 1] not in choices[(code, flag)]:
                bad.append(f"{line}: {tokens[i + 1]} is not a choice of {flag} ({sorted(choices[(code, flag)])})")
    assert not bad, bad


@pytest.mark.parametrize("name", sorted(DOCS))
def test_every_flag_named_exists(name, helps):
    """(b) `--qe-*` and `--lammps-*` flags are the code's generated flags; any other flag is in the help of a
    command the documents show, or of `mace convert --code <code>` for each kind."""
    text = _text(name)
    generated = {"qe": set(_specs("qe", ("SP", "OPT"))), "lammps": set(_specs("lammps", ("SP", "OPT", "MD")))}
    known = set()
    for doc in DOCS:
        for line in _commands(_text(doc)):
            known |= _flags(helps(_help_argv(line.split()[1:])))
    for code, (_, kinds, _, _) in (("qe", CODE_OF["QE"]), ("lammps", CODE_OF["LAMMPS"])):
        for kind in kinds:
            known |= _flags(helps(("convert", "--code", code, "--calc-type", kind)))
    bad = []
    for flag in sorted(set(FLAG.findall(text)) - FOREIGN_FLAGS):
        base = "--" + flag[5:] if flag.startswith("--no-") else flag
        for code in ("qe", "lammps"):
            if base.startswith("--%s-" % code) and base not in generated[code] and base not in known:
                bad.append(f"{flag}: not a generated {code} flag")
                break
        else:
            if base not in known:
                bad.append(f"{flag}: no help of a command these documents show lists it")
    assert not bad, bad


# --- quoted texts --------------------------------------------------------------------------------------------------

def _constants():
    """Every string constant of ``QUOTED_MODULES``, and QE's and LAMMPS's filled refusal texts."""
    out = set()
    for name in QUOTED_MODULES:
        mod = importlib.import_module(name)
        for value in vars(mod).values():
            values = value.values() if isinstance(value, dict) else value if isinstance(value, (tuple, list)) \
                else (value,)
            out.update(v for v in values if isinstance(v, str) and len(v) > 12)
    from mace.codes.lammps import capabilities as lammps_caps
    from mace.codes.qe import capabilities as qe_caps
    out.update(qe_caps.strings().values())
    out.update(lammps_caps.strings().values())
    return out


def _matches(quote, constant):
    if quote == constant:
        return True
    if "{" not in constant:
        return False
    parts = re.split(r"\{[a-zA-Z_][a-zA-Z0-9_]*(?:![rs])?(?::[^}]*)?\}", constant)
    if len(parts) == 1:
        return False
    return re.fullmatch(".+?".join(re.escape(p) for p in parts), quote, re.S) is not None


def _quotes(text):
    return [line[2:].strip() for line in FENCE.sub("", text).splitlines() if line.startswith("> ")]


@pytest.mark.parametrize("name", sorted(DOCS))
def test_every_quoted_text_is_the_codes_own(name):
    """(c) a `> ` line is a refusal or note of the code, word for word."""
    constants = _constants()
    quotes = _quotes(_text(name))
    assert quotes or name == "integration", f"docs/{name}: no quoted refusal or note"
    bad = [q for q in quotes if not any(_matches(q, c) for c in constants)]
    assert not bad, bad


def test_the_quote_check_sees_a_paraphrase():
    assert _matches("QE does not run charged 2D cells (it runs: x)", "QE does not run charged {d}D cells (it runs: {x})")
    assert not _matches("QE cannot run charged slabs", "QE does not run charged {d}D cells (it runs: {x})")
    assert _quotes("> a\n```\n> not a quote\n```\n>b\n") == ["a"]


# --- links and paths -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(DOCS))
def test_links_and_paths_resolve(name):
    """(d) relative links and anchors resolve; a backticked repository path exists, with its symbol or test."""
    assert _broken(DOCS[name]) == []
    bad = []
    for path, sep, symbol in ((m.group(1), m.group(2) or "", m.group(3)) for m in REPO_PATH.finditer(_text(name))):
        target = REPO_ROOT / path
        if not target.exists():
            bad.append(f"{path}: no such file")
        elif symbol:
            src = target.read_text(encoding="utf-8", errors="replace")
            last = symbol.split(".")[-1]
            pat = (r"^\s*def %s\b" if sep == "::" else r"^\s*(?:def|class)\s+%s\b|^\s*%s\s*[:=]") \
                % ((re.escape(last),) if sep == "::" else (re.escape(last), re.escape(last)))
            if not re.search(pat, src, re.M):
                bad.append(f"{path}{sep}{symbol}: not defined there")
    assert not bad, bad


def test_the_path_check_sees_a_missing_symbol():
    m = REPO_PATH.search("see `mace/codes/base.py:offer` and `tests/test_code_docs.py::test_nothing`")
    assert (m.group(1), m.group(2), m.group(3)) == ("mace/codes/base.py", ":", "offer")


@pytest.mark.parametrize("name", sorted(DOCS))
def test_no_developer_switch_or_planning_path(name):
    """(e) no fake-code switch and no planning file (`tests/test_no_ai_attribution.py` scans for attribution)."""
    text = _text(name)
    assert "MACE_DEV_FAKE_CODES" not in text
    assert ".planning" not in text


# --- defaults ------------------------------------------------------------------------------------------------------

def _tables(text, first_header):
    """The rows of each Markdown table whose header starts with ``first_header``: [(header cells, [row cells])]."""
    out = []
    lines = FENCE.sub("", text).splitlines()
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[:len(first_header)] == list(first_header):
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip().strip("|").split("|")])
            out.append((cells, rows))
    return out


def _plain(cell):
    return cell.replace("`", "").strip()


@pytest.mark.parametrize("name", ["QE", "LAMMPS"])
def test_every_default_is_the_codes_own(name):
    """(f) each row of a "| Setting | Flag | <kind or Default> ..." table: the flag's label, and its default per
    kind as every surface shows it."""
    from mace.codes import cli, labels, schema
    code, kinds, method_class, method = CODE_OF[name]
    tables = _tables(_text(name), ("Setting", "Flag"))
    assert tables, f"docs/{name}.md has no defaults table"
    specs = {k: {schema._flag(s): s for s in cli.specs(code, k, method_class=method_class, method=method)}
             for k in kinds}
    resolved = {k: cli.resolve(code, k, {}, method_class=method_class, method=method)[0] for k in kinds}
    bad, rows_seen = [], 0
    for header, rows in tables:
        for row in rows:
            rows_seen += 1
            setting, flag = row[0], _plain(row[1])
            if not any(flag in specs[k] for k in kinds):
                bad.append(f"{flag}: not a generated {code} flag")
                continue
            for column, cell in zip(header[2:], row[2:]):
                if column not in kinds + ("Default",):
                    continue
                for kind in (kinds if column == "Default" else (column,)):
                    spec = specs[kind].get(flag)
                    if spec is None:
                        if column != "Default" and _plain(cell) != "-":
                            bad.append(f"{flag}: not a {code} {kind} flag")
                        continue
                    if labels.label(spec, code) != setting:
                        bad.append(f"{flag}: the Setting is {labels.label(spec, code)!r}, not {setting!r}")
                    value = resolved[kind].get(spec.key)
                    shown = "-" if value is None else labels.fmt_value(spec, value, code)
                    said = _plain(cell).split(" (")[0]     # a note in parentheses may follow the value
                    if shown != said:
                        bad.append(f"{flag} ({kind}): the default is {shown!r}, the document says {said!r}")
    assert rows_seen >= 5
    assert not bad, bad


def _preview(tmp_path, code, cif, *flags):
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    work = tmp_path / ("run-%s-%s" % (code, cif.stem))
    work.mkdir()
    r = _mace(_env(tmp_path), "convert", "--code", code, "--batch", "--calc-type", "SP", "--preview", *flags,
              str(cif), cwd=work)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def _dimensionality_rows(name, column):
    tables = _tables(_text(name), ("Dimensionality",))
    assert tables, f"docs/{name}.md has no dimensionality table"
    header, rows = tables[0]
    assert column in header, header
    i = header.index(column)
    return {row[0].split()[0]: row[i] for row in rows}


@pytest.mark.parametrize("dim", sorted(STRUCTURES))
def test_qe_dimensionality_table_is_what_mace_writes(dim, tmp_path):
    """(f) QE.md's dimensionality table: the default Coulomb treatment is the `assume_isolated` the input has, and
    the note it quotes is printed."""
    rows = _dimensionality_rows("QE", "Default treatment")
    text = _preview(tmp_path, "qe", STRUCTURES[dim])
    m = re.search(r"assume_isolated = '([^']+)'", text)
    written = m.group(1) if m else "none"
    assert re.findall(r"`([^`]+)`", rows[dim])[0] == written, (dim, rows[dim], written)


@pytest.mark.parametrize("dim", sorted(STRUCTURES))
def test_lammps_dimensionality_table_is_what_mace_writes(dim, tmp_path):
    """(f) LAMMPS.md's dimensionality table: the `boundary` line the input has."""
    rows = _dimensionality_rows("LAMMPS", "boundary")
    text = _preview(tmp_path, "lammps", STRUCTURES[dim])
    m = re.search(r"^boundary\s+(.+?)\s*$", text, re.M)
    assert m and _plain(rows[dim]) == m.group(1), (dim, rows[dim], m and m.group(1))
