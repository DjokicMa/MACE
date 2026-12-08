"""Hidden (dot) folders and files of the served folder are not read through any route, as the Explorer never lists
them (round 322: "otherwise hidden files should remain hidden"); MACE's own entries stay readable
(test_uxr2_FIX14_mace_entries_api.py). Through the real ``mace_cli gui`` subprocess and HTTP: every route of the
route catalog (test_p5_route_security.py, plus the Phase 4 routes that read a path), each of its path parameters
set to each hidden path below, answers 403 with the sentence that names the hidden component; a CIF that is not
hidden still opens. A second test reads the server's dispatch for the routes that take a path and fails on one the
catalog leaves out."""
import ast
import json
import os
import urllib.parse

import pytest

import guiharness as H
import p4util as U
from test_p5_route_security import CHANGED, P5_ROUTES, _call, _set

# the keys that carry a path in a query or a body
KEYS = ("path", "a", "b", "source", "paths", "outputs", "db", "nac_from", "deck_rel", "script_rel", "folder", "root",
        "representative", "open", "hint", "dest")
# Phase 4 routes that read a path (not in P5_ROUTES; "text" and "compare" are in CHANGED)
PHASE4_READS = [
    ("GET", "raw", {"path": "structures/MgO.cif"}, ["path"], False),
    ("GET", "structure", {"path": "structures/MgO.cif"}, ["path"], False),
    ("GET", "trajectory", {"path": "outputs/Si_sp.out"}, ["path"], False),
    ("GET", "trajectory/compare", {"path": "outputs/Si_sp.out"}, ["path"], False),
    ("GET", "out/summary", {"path": "outputs/Si_sp.out"}, ["path"], False),
    ("GET", "out/step", {"path": "outputs/Si_sp.out", "a": "0", "b": "1"}, ["path"], False),
    ("GET", "bands", {"path": "outputs/Si_sp.out"}, ["path"], False),
    ("GET", "dos", {"path": "outputs/Si_sp.out"}, ["path"], False),
    ("GET", "db", {"path": "materials.db"}, ["path"], False),
    ("GET", "db/material", {"path": "materials.db", "id": "Ag2Br3"}, ["path"], False),
    ("GET", "db/build/info", {"folder": "structures"}, ["folder"], False),
    ("POST", "gallery/collect", {"kind": "structure", "source": {"type": "paths", "paths": ["structures/MgO.cif"]}},
     ["source.paths"], False),
    ("GET", "convergence", {"path": ["outputs/Si_sp.out", "outputs/Si_sp.out"]}, ["path"], False),
    ("GET", "out/live", {"path": "outputs/Si_sp.out"}, ["path"], False),
    # Move to Trash's question measures what would move (nothing moves): a read of each path
    ("POST", "files/trash", {"paths": ["structures"], "measure": True}, ["paths"], False),
]
# routes whose path keys name what they write (the write rules refuse a hidden target: rel_new, check_write), an
# editor session's own name, or a page id: not reads of a file by a path
NOT_READS = {"structure/save", "structure/export", "clean", "op", "open", "build/", "defect/info", "symmetrize/sweep",
             "symmetry/compute", "files/", "install/"}
# two rows of the security catalog send a key the route does not read as a path: gallery/collect reads
# source.paths (not paths) and convergence compares 2 to 24 outputs (one path is refused by its count first);
# each is checked by its own row above
MISDIRECTED = [r for r in P5_ROUTES + CHANGED if (r[1], tuple(r[2])) in (("gallery/collect", ("kind", "paths")),
                                                                        ("convergence", ("path",)))
               and not isinstance(r[2].get("path"), list)]
ROUTES = [r for r in P5_ROUTES + CHANGED if r not in MISDIRECTED] + PHASE4_READS
# routes that turn the read rule's refusal into their own sentence (the refusal comes from GuiState.resolve)
WRAPPED = {"docprefs": "path must be inside the served folder", "builder/": "is not a file in the served folder"}
# (route, key): not a read of that path by itself: Open Folder's own hidden rule (tested with its refusals); a restore
# looks up the version first (an unknown one is a 404), then its path passes resolve and check_write; volume/check
# reads b only after a is a cube
EXEMPT = {("open-folder", "path"), ("history/restore", "path"), ("volume/check", "b")}
HIDDEN_TEXT = "is a hidden folder or file; MACE GUI does not"

CIF = (H.EXAMPLES / "structures" / "MgO.cif").read_text()
HIDDEN = [".Xauthority", ".config/rclone/rclone.conf", ".config/mace/mp_api_key.env", ".globus/userkey.pem",
          ".vnc/passwd", "proj/.hidden/b.cif", "proj/.gitignore", ".mace_x/notes.cif", ".mace_context_w/notes.cif",
          ".mace_context_w/structures.db", ".mace_context_w/sub/materials.db", ".mace_context_w/materials.db",
          ".mace_arrays/7/logs/7-1_1.txt", ".mace_arrays/7/submitted.json", ".mace_arrays/7/logs/../../.Xauthority",
          ".mace/notes.cif", ".mace/builder/classes/x.txt", ".mace_scratch/x.out", ".mace_local/j.sh",
          "proj/l.cif", ".mace_context_u/materials.db", ".mace_context_v/materials.db"]
# links: a CIF to a hidden CIF; a workflow database to the key file; a workflow database to a database in a hidden
# folder (SQLite: only the resolved side refuses it)
LINKS = {"proj/l.cif": "../proj/.hidden/b.cif", ".mace_context_u/materials.db": "../.config/mace/mp_api_key.env",
         ".mace_context_v/materials.db": "../proj/.hidden/c.db"}
def _fill(root):
    """The hidden files: each holds what its name says (a CIF, an output, a database, plain text), so a route that
    reads it today answers with its contents."""
    out = (H.EXAMPLES / "outputs" / "Si_sp.out").read_text()
    db = (H.EXAMPLES / "materials.db").read_bytes()
    for rel in HIDDEN:
        p = root / os.path.normpath(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        if rel in LINKS:
            continue
        if p.suffix == ".cif":
            p.write_text(CIF)
        elif p.suffix == ".out":
            p.write_text(out)
        elif p.suffix == ".db" and p.name != "materials.db":
            p.write_bytes(db)
        else:
            p.write_text("plain text, not a database\n")      # .mace_context_w/materials.db too: not SQLite
    (root / ".mace_context_w" / "sub" / "materials.db").write_bytes(db)
    (root / "proj" / ".hidden" / "c.db").write_bytes(db)
    for rel, to in LINKS.items():
        os.symlink(to, root / rel)
    (root / "proj" / "a.cif").write_text(CIF)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fx14hid")
    root = H.examples_copy(tmp)
    (root / "proj").mkdir()
    _fill(root)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    yield base, root
    proc.terminate()
    proc.wait(timeout=15)


def _keys(data, params):
    """The row's path parameters, and a list of paths it sends (each list's first entry is replaced)."""
    out = list(params)
    for k, v in data.items():
        if k in KEYS and k not in out and isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            out.append(k)
    return out


def _get(data, dotted):
    for part in dotted.split("."):
        data = data.get(part) if isinstance(data, dict) else None
    return data


def _with(method, data, key, value):
    if isinstance(_get(data, key), list):
        return _set(data, key, [value] + _get(data, key)[1:])
    if method == "GET":
        return {**data, key: value}
    return _set(data, key, value)


def _refused(route, st, text):
    if st in (400, 403) and HIDDEN_TEXT in text:
        return True
    wrapped = next((w for r, w in WRAPPED.items() if route == r or (r.endswith("/") and route.startswith(r))), None)
    return st in (400, 403) and wrapped is not None and wrapped in text


def _error(r):
    if isinstance(r, dict):
        return str(r.get("error") or r.get("detail") or json.dumps(r))
    return r.decode("utf-8", "replace") if isinstance(r, bytes) else str(r)


@pytest.mark.parametrize("method, route, data, params, writes", [r for r in ROUTES if _keys(r[2], r[3])],
                         ids=[f"{r[0]} {r[1]}" for r in ROUTES if _keys(r[2], r[3])])
def test_every_route_refuses_every_hidden_path(served, method, route, data, params, writes):
    base, root = served
    gen = U.req(base, "api/info")[2]["root_gen"]
    if method == "POST" and "root_gen" not in data:
        data = {**data, "root_gen": gen}
    bad = []
    for key in _keys(data, params):
        if (route, key) in EXEMPT:
            continue
        for rel in HIDDEN:
            sent = _with(method, data, key, rel)
            if method == "GET" and any(isinstance(v, list) for v in sent.values()):
                st, _, r = U.req(base, f"api/{route}?" + urllib.parse.urlencode(sent, doseq=True))
            else:
                st, _, r = _call(base, method, route, sent)
            text = _error(r)
            if not _refused(route, st, text):
                bad.append((key, rel, st, text[:160]))
    assert not bad, f"{route}: {len(bad)} hidden reads not refused: {bad[:6]}"


def test_a_cif_that_is_not_hidden_still_opens(served):
    base, root = served
    for route in ("structure", "file", "read-as", "text"):
        st, _, r = U.req(base, f"api/{route}?path=proj/a.cif")
        # a route that reads the CIF with ASE answers 503 "needs the package ase" where ASE is missing, as before
        assert st == 200 or (st == 503 and "needs the package ase" in _error(r)), (route, st, r)


def test_a_workflow_folder_and_a_typed_database_in_a_hidden_folder_are_refused(served):
    base, root = served
    st, _, r = U.req(base, "api/workflow/status?id=workflow_20261015_000000_abcd&folder=.config")
    assert st == 403 and ".config is a hidden folder or file" in _error(r), (st, r)
    st, _, r = U.req(base, "api/db/build/info?folder=structures&db=.hidden/x.db")
    assert st == 403 and ".hidden is a hidden folder or file" in _error(r), (st, r)


def test_the_mcp_setup_tools_refuse_a_hidden_structure(served):
    pytest.importorskip("ase")
    from mace.mcp_server.context import ServerConfig, ToolContext
    from mace.mcp_server.tools import codes as mcp_codes
    base, root = served
    with pytest.raises(Exception) as e:
        mcp_codes.setup_code_preview(ToolContext(ServerConfig(root=root)),
                                     {"code": "qe", "calc_type": "SP", "structure": "proj/.hidden/b.cif"})
    assert ".hidden is a hidden folder or file; MACE GUI does not open it." in str(e.value)


def _blocks():
    """{route: path keys its dispatch block reads} from mace/gui/server.py: a key read in the block itself, or in a
    function of mace/gui the block calls with the query or the body."""
    gui = H.REPO_ROOT / "mace" / "gui"

    def keys_in(node):
        ks = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                f = n.func
                nm = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                arg = n.args[1] if nm == "_q" and len(n.args) >= 2 else n.args[0] if nm == "get" and n.args else None
                if isinstance(arg, ast.Constant) and arg.value in KEYS:
                    ks.add(arg.value)
        return ks
    funcs = {}
    for f in gui.glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs.setdefault(n.name, set()).update(keys_in(n))

    def names(test):
        out = []
        for n in ast.walk(test):
            if isinstance(n, ast.Compare) and isinstance(n.left, ast.Name) and n.left.id == "route":
                for c in n.comparators:
                    if isinstance(c, ast.Constant):
                        out.append(c.value)
                    elif isinstance(c, (ast.Tuple, ast.Set, ast.List)):
                        out += [e.value for e in c.elts if isinstance(e, ast.Constant)]
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "startswith" \
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == "route" and n.args \
                    and isinstance(n.args[0], ast.Constant):
                out.append(n.args[0].value)
        return out
    blocks = {}
    for n in ast.walk(ast.parse((gui / "server.py").read_text())):
        if isinstance(n, ast.If) and names(n.test):
            body = ast.Module(body=n.body, type_ignores=[])
            ks = keys_in(body)
            for c in ast.walk(body):
                if isinstance(c, ast.Call) and any(isinstance(a, ast.Name) and a.id in ("query", "body") for a in c.args):
                    nm = c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "")
                    ks |= funcs.get(nm, set())
            for r in names(n.test):
                blocks.setdefault(r, set()).update(ks)
    return {r: k for r, k in blocks.items() if k and not r.startswith("test/")}


def test_every_route_that_reads_a_path_is_in_the_catalogue():
    listed = {r[1] for r in ROUTES}
    missing = sorted(r for r in _blocks() if r not in listed and r not in NOT_READS
                     and not (r.endswith("/") and any(x.startswith(r) for x in listed)))
    assert not missing, f"routes that read a path and are not checked for hidden paths: {missing}"
