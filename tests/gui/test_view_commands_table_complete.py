"""Every viewport command the page offers and every 3D viewer it constructs has its place in the declared table
(tests/gui/view_commands_table.py): a row, a column, or an exclusion with its reason. Read from the page's own
sources (js/actions.js, every viewer(...) call), never from the table's lists, so a new command or a new view
fails here, naming it, until its row or column is written. No browser."""
import re
from pathlib import Path

import pytest

import view_commands_table as T

STATIC = Path(__file__).resolve().parents[2] / "mace" / "gui" / "static"
ACTIONS = (STATIC / "js" / "actions.js").read_text(encoding="utf-8")
ROWS = {cid for cid, _ in T.COMMANDS}
IDS = re.compile(r'"((?:view|file|edit|tool|select|build|viewport|explorer|calc)\.[A-Za-z0-9.]+)"')


def _block(start, end):
    """The text of actions.js from the first line holding ``start`` up to the next ``end`` after it."""
    i = ACTIONS.index(start)
    return ACTIONS[i:ACTIONS.index(end, i)]


def _view_menu():
    return set(IDS.findall(_block('{ label: "View", items: [', "\n  //")))


def _window_menu():
    return set(IDS.findall(_block('{ label: "Window"', "\n  {")))


def _context_empty():
    return set(IDS.findall(_block("  empty: [", "\n  explorer:")))


def _toolbar():
    return set(IDS.findall(_block("export const TOOLBAR = [", "\n];")))


def _keyed_view_commands():
    """The id (a literal, or a template as a pattern) of every register(...) of category View with keys."""
    out = []
    for m in re.finditer(r"register\(\{\s*\n?\s*id: (\"[^\"]+\"|`[^`]+`)(.{0,400}?)\}\)", ACTIONS, re.S):
        idx, rest = m.group(1), m.group(2)
        if 'category: "View"' not in rest or not re.search(r"keys: \[[^\]]", rest):
            continue
        out.append(idx)
    return out


def _known(cid):
    return cid in ROWS or cid in T.EXCLUDED


def test_every_viewport_command_has_a_row():
    window = _window_menu()
    offered = (_view_menu() | _context_empty() | _toolbar()) - window
    missing = sorted(c for c in offered if not _known(c))
    assert not missing, f"viewport commands with no row in view_commands_table.py: {missing}"


def test_every_keyed_view_command_has_a_row():
    window = _window_menu()
    missing = []
    for idx in _keyed_view_commands():
        if idx.startswith('"'):
            cid = idx.strip('"')
            if cid not in window and not _known(cid):
                missing.append(cid)
            continue
        # a template id (`view.along${ax}`): each id it makes must be known; it must make at least one known id
        pat = re.compile("^" + re.sub(r"\\\$\\\{[^}]*\\\}", ".+", re.escape(idx.strip("`"))) + "$")
        if not any(pat.match(c) for c in ROWS | set(T.EXCLUDED) | window):
            missing.append(idx)
    assert not missing, f"keyed View commands with no row in view_commands_table.py: {missing}"


VIEWER_CALL = re.compile(r"(?<![A-Za-z0-9_])viewer\(\s*([^)\s][^)]*)\)")


def _viewer_calls():
    for f in sorted([STATIC / "app.js", *(STATIC / "js").rglob("*.js")]):
        rel = f.relative_to(STATIC).as_posix()
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith(("//", "*", "/*")) or "function viewer(" in line:
                continue
            for m in VIEWER_CALL.finditer(line):
                yield rel, n, m.group(1).strip()


def test_every_viewer_the_page_constructs_has_a_column():
    missing = []
    for rel, n, arg in _viewer_calls():
        lit = re.fullmatch(r"[\"'`]([^\"'`$]+)[\"'`]", arg)
        if lit:
            if lit.group(1) not in T.VIEWERS:
                missing.append(f"{rel}:{n} viewer({arg})")
        elif (rel, arg) not in T.VIEWER_CALLS:
            missing.append(f"{rel}:{n} viewer({arg})")
    assert not missing, f"viewers with no column in view_commands_table.py: {missing}"


def test_the_table_is_whole():
    """Each row has a target for each of the 20 views, each column names how it opens, each target is one of the
    declared ones, and every view a viewer maps to is a column."""
    assert len(T.COMMANDS) == len(ROWS) == len(T.CELLS)
    texts = {v for k, v in vars(T).items() if re.fullmatch(r"T\d+", k)}
    kinds = {T.W, T.DLG, T.HOST, T.OWED, T.LATER, T.NOT_YET, T.SLICE_STEP} | texts
    for cid, row in T.CELLS.items():
        assert cid in ROWS, cid
        assert list(row) == T.COLUMNS, cid
        for view, cell in row.items():
            for target in cell if isinstance(cell, tuple) else (cell,):
                assert target in kinds, (cid, view, target)
    for cols in [*T.VIEWERS.values(), *T.VIEWER_CALLS.values()]:
        assert set(cols) <= set(T.COLUMNS)
    assert all(v["open"] and v["viewer"] for v in T.VIEWS.values())
    for cid, view, route in T.ALWAYS:
        assert cid in T.CELLS and view in T.VIEWS and route in ("run", "key", "menu", "palette"), (cid, view, route)


@pytest.mark.parametrize("probe", ['register({ id: "view.newThing", title: "New", category: "View", keys: ["Shift+Q"], run: () => 0 })'])
def test_a_new_keyed_view_command_would_fail_here(probe, monkeypatch):
    """The check is not vacuous: a keyed View command added to the page's source is found and named."""
    monkeypatch.setattr(__import__(__name__), "ACTIONS", ACTIONS + "\n" + probe + "\n")
    assert '"view.newThing"' in _keyed_view_commands()


@pytest.mark.parametrize("probe", ['  const v = M.viewer("viewer-new");', "  v = M().viewer(`pane-${n}`);"])
def test_a_new_viewer_would_fail_here(probe, tmp_path, monkeypatch):
    """The viewer check is not vacuous: a viewer(...) call added to the page's source, with a literal id the table
    does not know or a computed one, is named."""
    js = tmp_path / "js"
    js.mkdir()
    (tmp_path / "app.js").write_text("", encoding="utf-8")
    (js / "new_view.js").write_text(probe + "\n", encoding="utf-8")
    monkeypatch.setattr(__import__(__name__), "STATIC", tmp_path)
    with pytest.raises(AssertionError, match=r"js/new_view\.js:1 viewer\("):
        test_every_viewer_the_page_constructs_has_a_column()
