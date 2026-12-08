"""docs/builder.md says what the Builder's code does.

Every kind of the page's tables is checked against the registry (its title, id, alias, group, periodicities,
components, replay class), every menu path against the manifest the GUI reads (``mace build list --all --json``)
and the classic Build actions of ``actions.js``, every license row against ``mace.builder.licenses.COMPONENTS``,
every pin against the Builder block of ``requirements-optional.txt``, every quoted reason against the template it
comes from, every verdict and exit status against ``mace.builder.record``, and every command against the parser
that reads it. A renamed kind, a changed license string, a new pin or a moved menu entry fails this file. Nothing
here pins a value of its own: each expectation is read from the code when the test runs.

ASE-free: the registry, ``deps``, ``licenses``, ``record`` and the CLI parser import no optional package. The
manifest and the ``mace <command> --help`` checks are subprocesses through ``mace_cli`` (the real invocation path).
"""
import json
import re
import shlex
from functools import lru_cache
from pathlib import Path

import pytest

from helpers import mace_env, run_mace

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "builder.md"
ACTIONS_JS = REPO / "mace" / "gui" / "static" / "js" / "actions.js"
REQUIREMENTS = REPO / "requirements-optional.txt"
EXAMPLES_MANIFEST = REPO / "examples" / "suite" / "MANIFEST.json"

#: the page's sections, in this order (the headings of its "##" level)
SECTIONS = ["What the Builder is", "A first build", "The kinds", "What each kind needs", "Licenses and opt-ins",
            "Build records and rebuilds", "Saving to materials.db", "Enumerations",
            "Screening and the hand-off to a workflow", "Biomolecules", "Topologies", "GPU steps", "Examples",
            "Limits", "Citing"]
KIND_HEADER = ["Kind", "Id", "In the GUI", "Builds from", "Makes", "Needs", "Replay"]
LICENSE_HEADER = ["Component", "License", "Use", "Result tag", "Needs", "How MACE gets it"]
PIN_HEADER = ["Pin", "License", "Kinds"]
VERDICT_HEADER = ["Verdict", "Exit status", "Means"]
#: the page's words for a license verdict (the code's words are ``default``, ``opt-in``)
USE_WORDS = {"default": "used when installed", "opt-in": "opt-in"}
NONE = "—"

BOLD_PATH = re.compile(r"\*\*(Build › [^*]+?)\*\*")
FENCE = re.compile(r"^```([a-z]*)\n(.*?)^```", re.M | re.S)
TICK = re.compile(r"`([^`]+)`")


# --- the page -------------------------------------------------------------------------------------------------------

def _page() -> str:
    assert PAGE.is_file(), "docs/builder.md does not exist"
    return PAGE.read_text(encoding="utf-8")


def _sections(text: str):
    """``{heading: body}`` of the page's "##" sections, and the headings in page order."""
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    heads = [h.strip() for h in parts[1::2]]
    return dict(zip(heads, parts[2::2])), heads


def _section(name: str) -> str:
    secs, _ = _sections(_page())
    assert name in secs, f"docs/builder.md has no '## {name}' section"
    return secs[name]


def _cells(line: str):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _tables(text: str):
    """Every Markdown table of ``text`` as ``(header cells, [row cells, ...])``, fenced blocks left out."""
    text = FENCE.sub("", text)
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            head, rows, j = _cells(lines[i]), [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(_cells(lines[j]))
                j += 1
            out.append((head, rows))
            i = j
        else:
            i += 1
    return out


def _table(text: str, header):
    found = [rows for head, rows in _tables(text) if head == header]
    assert found, f"no table with the header {' | '.join(header)}"
    for rows in found:
        for row in rows:
            assert len(row) == len(header), f"a row has {len(row)} cells, not {len(header)}: {row}"
    return [row for rows in found for row in rows]


def _bold_paths(text: str):
    return [" ".join(p.split()) for p in BOLD_PATH.findall(text)]


def _ticks(cell: str):
    return TICK.findall(cell)


# --- the code -------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _reg():
    from mace.builder import cli
    return cli.registry()


def _kinds():
    return [k for k in _reg().kinds() if not k.hidden]


def _labels(periods) -> str:
    from mace.builder import _labels as labels
    return labels(periods)


@lru_cache(maxsize=1)
def _manifest():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        r = run_mace("build", "list", "--all", "--json", cwd=tmp, env=mace_env(tmp), timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


def _menu_path(category: str, title: str, placed: bool = False) -> str:
    """A Builder kind (placed) is in Build › Builder; a classic Build action in Build itself."""
    head = "Build › Builder" if placed else "Build"
    if category == "Build":
        return f"{head} › {title}"
    assert category.startswith("Build: "), category
    return f"{head} › {category[len('Build: '):]} › {title}"


@lru_cache(maxsize=1)
def _classic_actions():
    """``{action id: (category, title)}`` of the Build actions ``actions.js`` registers itself."""
    js = ACTIONS_JS.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r'register\(\{ id: "([\w.]+)", title: "([^"]+)", category: "([^"]+)"', js):
        out[m.group(1)] = (m.group(3), m.group(2))
    for m in re.finditer(r'\[([^\]]+)\]\.forEach\(\(d\) => register\(\{ id: `([\w.]+)\$\{d\.toLowerCase\(\)\}`, '
                         r'title: `\$\{d\}…`,\s*category: "([^"]+)"', js):
        for name in re.findall(r'"([^"]+)"', m.group(1)):
            out[m.group(2) + name.lower()] = (m.group(3), name + "…")
    return out


def _gui_paths(kind_id: str):
    """The menu paths of a kind: its placement's, else those of its classic actions."""
    entry = next(k for k in _manifest()["kinds"] if k["id"] == kind_id)
    if entry["placement"]:
        return [_menu_path(entry["placement"]["category"], entry["placement"]["menu_title"], placed=True)]
    actions = _classic_actions()
    return [_menu_path(*actions[a]) for a in entry["action_ids"]]


def _pins():
    """The pin lines of requirements-optional.txt's Builder block (from its "# The Builder" comment to the end)."""
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("# The Builder ("))
    return [line.strip() for line in lines[start:] if line.strip() and not line.startswith("#")]


def _pin_name(pin: str) -> str:
    return re.split(r"[<>=!~;\[ ]", pin, maxsplit=1)[0]


def _expected_reasons():
    """Every reason text a kind of the registry can give through the deps and license templates, keyed by text,
    with the template name it comes from."""
    from mace.builder import deps, licenses
    from mace.core.refusal import NEEDS_ACK
    out = {}
    for k in _kinds():
        for name in k.components:
            p = deps.COMPONENTS[name]
            # julia's reason as when julia is missing (the doc quotes that one), whatever this machine has
            why = deps.MISSING_PROGRAM.format(kind="{kind}", program="julia", hint=p.hint) if p.kind == "julia" \
                else deps._missing(p)
            out[why.replace("{kind}", k.title)] = \
                {"python": "MISSING_PACKAGE", "program": "MISSING_PROGRAM", "julia": "MISSING_PROGRAM",
                 "env": "MISSING_ENV", "asset": "MISSING_ASSET"}.get(deps.COMPONENTS[name].kind)
            c = licenses.COMPONENTS.get(name)
            if c is not None and c.ack_required:
                out[NEEDS_ACK.format(what=k.title, how=licenses.ACK_HOW.format(tool=name))] = "NEEDS_ACK"
            if c is not None and c.key_required:
                out[deps.NEEDS_KEY.format(kind=k.title)] = "NEEDS_KEY"
        if k.accepts:
            out[deps.NO_SOURCE.format(kind=k.title)] = "NO_SOURCE"
            for actual in sorted({0, 1, 2, 3} - set(k.accepts)):
                out[deps.WRONG_INPUT.format(kind=k.title, accepted=_labels(k.accepts),
                                            actual=deps.period_label(actual))] = "WRONG_INPUT"
    out.pop(None, None)
    return out


# --- the cases ------------------------------------------------------------------------------------------------------

def test_sections_in_order():
    _, heads = _sections(_page())
    assert heads == SECTIONS


def _kind_rows():
    """``{kind id: (group heading, row cells)}`` of the page's kind tables, and the group headings in order."""
    body = _section("The kinds")
    parts = re.split(r"^### (.+)$", body, flags=re.M)
    rows, order = {}, []
    for head, text in zip(parts[1::2], parts[2::2]):
        head = head.strip()
        order.append(head)
        for row in _table(text, KIND_HEADER):
            ids = _ticks(row[1])
            assert ids, f"{head}: a row without an id: {row}"
            assert ids[0] not in rows, f"{ids[0]} has two rows"
            rows[ids[0]] = (head, row)
    return rows, order


def test_a_every_kind_has_one_row_under_its_group():
    from mace.builder.base import GROUPS
    rows, order = _kind_rows()
    labels = dict(GROUPS)
    kinds = _kinds()
    used = [g for g, _ in GROUPS if any(k.group == g for k in kinds)]
    assert order == [labels[g] for g in used], "the group headings follow base.GROUPS (groups with kinds)"
    assert set(rows) == {k.id for k in kinds}, "every registered kind, and nothing else"
    hidden = {k.id for k in _reg().kinds(include_hidden=True) if k.hidden}
    assert not hidden & set(re.findall(r"`([a-z]+\.[a-z_]+)`", _page())), "a hidden kind is named"
    for k in kinds:
        head, row = rows[k.id]
        assert head == labels[k.group], f"{k.id} is under {head}, not {labels[k.group]}"
        assert row[0] == k.title, f"{k.id}: the title is {k.title!r}, the page says {row[0]!r}"


def test_b_each_row_states_the_registry_facts():
    rows, _ = _kind_rows()
    for k in _kinds():
        _, (title, ident, gui, src, makes, needs, replay) = rows[k.id]
        assert _ticks(ident)[0] == k.id
        if k.alias:
            assert _ticks(ident)[1:] == [k.alias] and "alias" in ident, f"{k.id}: alias {k.alias}"
        else:
            assert len(_ticks(ident)) == 1, f"{k.id} has no alias"
        assert src == (_labels(k.accepts) if k.accepts else "nothing"), f"{k.id}: builds from"
        want = _labels(k.produces) if k.produces else "a report"
        assert makes == want + (" (job folder)" if k.enumerates else ""), f"{k.id}: makes"
        assert (_ticks(needs) if needs != NONE else []) == list(k.components), f"{k.id}: needs"
        word = replay.split()[0]
        assert word == k.replay, f"{k.id}: replay {k.replay}"
        if k.replay == "tolerance":
            tol = re.search(r"\(([\d.]+) Å\)", replay)
            assert tol and float(tol.group(1)) == k.replay_tol, f"{k.id}: tolerance {k.replay_tol} Å"
        else:
            assert replay == k.replay


def test_c_the_license_table_is_the_codes():
    from mace.builder import licenses
    rows = {(_ticks(r[0]) or [""])[0]: r for r in _table(_section("Licenses and opt-ins"), LICENSE_HEADER)}
    listed = {n: c for n, c in licenses.COMPONENTS.items() if c.verdict in USE_WORDS}
    assert set(rows) == set(listed), "one row per component that is used when installed or an opt-in"
    for name, c in listed.items():
        _, lic, use, tag, needs, how = rows[name]
        assert lic == c.license, f"{name}: the code's license is {c.license!r}"
        assert use == USE_WORDS[c.verdict], f"{name}: {c.verdict}"
        assert tag == (c.tag or NONE), f"{name}: result tag {c.tag!r}"
        want = [w for w, on in (("an acknowledgment", c.ack_required), (f"`{c.key_required}`", c.key_required)) if on]
        assert needs == (" and ".join(want) or NONE), f"{name}: needs"
        assert ("shipped with MACE" in how) == (c.source == "bundled"), f"{name}: source {c.source}"
    page = FENCE.sub("", _page())                     # a fenced block quotes the code's own texts
    for name, c in licenses.COMPONENTS.items():
        if c.verdict != "excluded":
            continue
        for para in re.split(r"\n\s*\n", page):
            if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", para, re.I):
                assert "never used" in para.lower(), f"the excluded {name} is named as usable: {para}"


def test_c_the_framework_attribution_is_quoted_as_the_code_has_it():
    from mace.builder import envs
    blocks = [b for lang, b in FENCE.findall(_section("Licenses and opt-ins")) if lang == "text"]
    assert any([line for line in b.splitlines() if line.strip()] == list(envs.ATTRIBUTION) for b in blocks)


def test_d_every_pin_and_only_the_pins():
    pins = _pins()
    rows = _table(_section("What each kind needs"), PIN_HEADER)
    named = [(_ticks(r[0]) or [""])[0] for r in rows]
    assert named == pins, "the pin table lists requirements-optional.txt's Builder block, in its order"
    names = {_pin_name(p).lower() for p in pins}
    installation = (REPO / "INSTALLATION.md").read_text(encoding="utf-8")
    rows = "\n".join(line for line in installation.splitlines() if line.startswith("|") and "Builder" in line)
    assert "requirements-optional.txt" in rows, "INSTALLATION.md's Builder rows"
    for m in re.finditer(r"pip install ([^`)\n]+)", _page() + "\n" + rows):
        for word in m.group(1).split():
            if word.startswith("-"):
                assert word == "-r", m.group(0)
                continue
            if word == "requirements-optional.txt":
                continue
            assert _pin_name(word).lower() in names, f"{word} is not a pin of the Builder block"
    for m in re.finditer(r"\b([A-Za-z][\w-]*)(>=[\d.]+)", _page()):
        pin = next((p for p in pins if _pin_name(p).lower() == m.group(1).lower()), None)
        assert pin and m.group(2) in pin, f"{m.group(0)}: the file says {pin}"


def test_e_quoted_reasons_are_the_templates():
    from mace.builder import deps
    blocks = [b for lang, b in FENCE.findall(_section("What each kind needs")) if lang == "text"]
    assert blocks, "the reasons block"
    lines = [line for line in blocks[0].splitlines() if line.strip()]
    expected = _expected_reasons()
    seen = set()
    for line in lines:
        assert line in expected, f"not a reason the code gives: {line}"
        seen.add(expected[line])
    assert seen >= set(deps.TEMPLATES) | {"NEEDS_ACK"}, f"one example of each reason: {sorted(seen)}"


def test_f_verdicts_and_exit_statuses():
    from mace.builder import record
    rows = _table(_section("Build records and rebuilds"), VERDICT_HEADER)
    assert [_ticks(r[0])[0] for r in rows] == list(record.VERDICTS)
    for r in rows:
        assert int(r[1]) == record._EXIT[_ticks(r[0])[0]], r


def _commands():
    out = []
    for lang, block in FENCE.findall(_page()):
        if lang not in ("", "bash", "sh"):
            continue
        for line in block.splitlines():
            line = line.strip()
            if line.startswith("mace "):
                out.append(line)
    return out


def test_g_build_commands_parse():
    from mace.builder import cli
    reg = _reg()
    seen = 0
    for line in _commands():
        argv = shlex.split(line, comments=True)
        if argv[1] != "build":
            continue
        seen += 1
        try:
            if argv[2] == "run" and "--resume" in argv:
                cli._run_parser().parse_args(argv[3:])
            elif argv[2] == "run":
                kind = reg.get(argv[3])
                cli._run_parser(kind, reg.specs(kind), academic="--academic" in argv).parse_args(argv[4:])
            else:
                cli.parser().parse_args(argv[2:])
        except SystemExit:
            pytest.fail(f"does not parse: {line}")
    assert seen >= 5


def test_g_other_commands_exist(tmp_path):
    words = sorted({tuple(shlex.split(c)[1:2]) for c in _commands() if shlex.split(c)[1] != "build"})
    assert words, "the page names other mace commands (examples, gui, mcp, workflow)"
    for (word,) in words:
        r = run_mace(word, "--help", cwd=tmp_path, env=mace_env(tmp_path), timeout=300)
        assert r.returncode == 0, f"mace {word} --help: {r.stderr[-800:]}"


def _tool_names():
    from mace.builder import mcp
    return set(mcp.FIXED) | {k.mcp_tool for k in _kinds() if k.mcp_tool}


def test_h_mcp_tools_on_the_page():
    from mace.builder import mcp
    page = _page()
    named = set(re.findall(r"`((?:builder|structure)_[a-z0-9_]+)`", page))
    assert named <= _tool_names(), f"not an MCP tool of the Builder: {sorted(named - _tool_names())}"
    assert set(mcp.FIXED) <= named, "the seven Builder tools"


def test_h_mcp_docs_list_the_builder_tools():
    from mace.builder import mcp
    text = (REPO / "docs" / "mcp.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`(builder_[a-z0-9_]+)`", text))
    assert set(mcp.FIXED) <= named and named <= _tool_names()


def test_i_menu_paths_come_from_the_manifest():
    man = _manifest()
    from mace.builder.base import GROUPS
    rows, _ = _kind_rows()
    allowed, submenus = set(), {"Build"}
    for entry in man["kinds"]:
        if entry["id"] not in rows:
            continue
        paths = _gui_paths(entry["id"])
        allowed |= set(paths)
        submenus |= {" › ".join(p.split(" › ")[:-1]) for p in paths if p.count(" › ") >= 2}
        gui = rows[entry["id"]][1][2]
        assert _bold_paths(gui) == paths, f"{entry['id']}: its menu path is {paths}"
    categories = {p.split(" › ")[-1] for p in submenus if " › " in p}
    for label in dict(GROUPS).values():
        if label not in categories:
            assert not re.search(rf"Build ›\s+(Builder ›\s+)?{re.escape(label)}\s+›", _page()), f"no Build › {label} submenu exists"
    for path in _bold_paths(_page()):
        assert path in allowed or path in submenus, f"not a menu path of the GUI: {path}"


def test_j_readme_index_and_third_party_table():
    from mace.builder import licenses
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for doc in sorted((REPO / "docs").glob("*.md")) + sorted((REPO / "docs" / "developer").glob("*.md")):
        assert f"]({doc.relative_to(REPO).as_posix()})" in readme, doc.name
    part = readme.split("Optional third-party software and data the Builder uses", 1)[1]
    rows = {(_ticks(r[0]) or [""])[0]: r for head, rs in _tables(part)[:1] for r in rs}
    listed = {n: c for n, c in licenses.COMPONENTS.items() if c.verdict in USE_WORDS}
    assert set(rows) == set(listed)
    for name, c in listed.items():
        assert ("shipped with MACE" in " ".join(rows[name])) == (c.source == "bundled"), name


def _dois(texts):
    return {m.group(0).rstrip(".,);") for t in texts for m in re.finditer(r"10\.\d{4,9}/[^\s,;]+", t)}


def test_k_citations_hold_every_builder_doi():
    from mace.builder import licenses
    text = (REPO / "docs" / "citations.md").read_text(encoding="utf-8")
    part = text.split("## The Builder (mace build, the GUI's Build menu)", 1)[1].split("\n## ", 1)[0]
    want = _dois(t for k in _kinds() for t in k.citations) | _dois(
        t for c in licenses.COMPONENTS.values() for t in c.citation)
    assert want and want <= _dois([part]), sorted(want - _dois([part]))


def test_k_the_page_links_the_builder_citations():
    assert "](citations.md#the-builder-mace-build-the-guis-build-menu)" in _section("Citing")


def test_l_examples_section_matches_the_suite_manifest():
    builder = json.loads(EXAMPLES_MANIFEST.read_text(encoding="utf-8"))["sections"]["builder"]
    body = _section("Examples")
    assert f"examples/suite/{builder['folder']}/" in body
    assert builder["title"] in body
    families = {f["id"] if isinstance(f, dict) else f for f in builder.get("families", [])}
    named = set(re.findall(rf"examples/suite/{re.escape(builder['folder'])}/([\w-]+)/", body))
    assert named <= families, f"families the suite does not hold: {sorted(named - families)}"
    # the page names the folders only as <family>/<recipe>/, so the families are held against the suite's folders
    folders = {p.name for p in (EXAMPLES_MANIFEST.parent / builder["folder"]).iterdir() if p.is_dir()}
    assert families and families == folders, f"manifest families {sorted(families)} != folders {sorted(folders)}"
    assert f"examples/suite/{builder['folder']}/<family>/<recipe>/" in body


def test_gpu_and_enumerating_kinds_are_listed():
    ids = {k.id for k in _kinds()}
    gpu = set(_ticks(_section("GPU steps"))) & ids
    assert gpu == {k.id for k in _kinds() if k.gpu}
    enum = set(_ticks(_section("Enumerations"))) & ids
    assert enum == {k.id for k in _kinds() if k.enumerates}


def test_m_hygiene():
    from mace.builder import cli
    page = _page()
    assert ".planning" not in page
    for pat in (r"\bPB-[A-Z]", r"\bBK\d", r"\b[Rr]ound \d", r"\bdecision \d", r"\bCODES\b", r"\bWP\b"):
        assert not re.search(pat, page), pat
    for var in (cli.TEST_HOOKS_ENV, cli.TEST_KINDS_ENV, "MACE_GUI_TEST_HOOKS", "MACE_GUI_TEST_BUILDER_KINDS",
                "MACE_KETCHER_URL", "MACE_EPINET_ARCHIVE_URL", "MACE_EPINET_ARCHIVE_SHA256"):
        assert var not in page, var
    assert not re.search(r"\bGPU ?[1-9]\b|device [1-9]\b|MACE_GUI_GPU=[1-9]", page), "only the default device"
    assert not re.search(r"\bdev-(amd|intel)\d*\b|\bworkstation\b", page, re.I), "a machine name"
