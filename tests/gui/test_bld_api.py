"""The Builder's GUI API (BUILDER §12.1, PB-A4) through the real `mace gui` child process and its spawned
pool workers: the kind manifest and forms, builds through the registry with the build record in the
document's provenance (BK85), the pool rule (BK14), the limits (BK85a), `on_finish` under the writer lock
(BK58), seeded previews (§2.3), the job listing (BK65), tool setup (BK25), and the fetched-asset path with
its own capability and security policy (BK86), checked in Firefox and, when a chromedriver is found, in
Chromium. Kinds no real module has yet come from tests/gui/bld_fake_kinds.py (MACE_GUI_TEST_BUILDER_KINDS).

Sources of the expected values (V2): status codes are HTTP semantics (403 no capability or no token, 404
unknown, 409 busy or license first, 202 a task); the alias documents are compared with what
`/api/build/<id>` answers in the same server and with `tests/gui/test_builders_api.py` (run unchanged
beside this file); records and estimates are recomputed in this process from the registry and
`mace.builder.cell`; `WriterBusy`'s text is read from `mace.gui.dbwriters`; job ids are recomputed with
hashlib from the real path; the listing limit 500 is BK65's design constant (`mace.builder.jobs.MAX_LIMIT`);
the fake kinds' results are known by construction; the asset policy was chosen in the two browsers
(recorded at ASSET_CSP below).
"""
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import guiharness as H
import p4util as U

GUI_DIR = Path(__file__).resolve().parent
STUB = GUI_DIR / "data" / "builder_asset_stub"
DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
DIAMOND_REL = "structures/diamond_opt.cif"
M2 = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
FAKE = "bld_fake_kinds"
needs_ase = H.needs_ase

# The asset policy, chosen 2026-11-04 by the stub in headless Firefox 158.0.1 (geckodriver 0.37.1) and Brave
# 156.0.8078.48 (Chromium 156, chromedriver 156.0.8078.80), starting from BK86's text: with
# `connect-src 'none'` both browsers refuse the stub's fetch of stub.wasm and worker.js ("NetworkError when
# attempting to fetch resource" / "Failed to fetch"); without `worker-src blob:` both block the Worker
# ("worker-src blocked blob"); without 'wasm-unsafe-eval' both block instantiateStreaming; and the opaque
# frame's fetch is a CORS request, refused in both without Access-Control-Allow-Origin ("null" is enough).
# `connect-src` limited to the tool's capability path works in both (the narrowest policy tried).
ASSET_CSP = ("sandbox allow-scripts; default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; "
             "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src {connect}; "
             "worker-src blob:; frame-ancestors 'self'; base-uri 'none'; form-action 'none'")


def _install(data_home, tool, tamper=None):
    """The stub bundle as `tool` in a test's own XDG_DATA_HOME, with its manifest (sha256 per file); a
    file named by `tamper` is changed after its hash was taken."""
    folder = Path(data_home) / "mace-tool" / "builder" / tool
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    files = {}
    for p in sorted(STUB.iterdir()):
        if p.name == "README":
            continue
        shutil.copyfile(p, folder / p.name)
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"schema": "mace.builder.assets/1", "tool": tool,
                                                      "version": "stub-1", "files": files}))
    if tamper:
        with open(folder / tamper, "ab") as fh:
            fh.write(b"\n// changed after the manifest\n")
    return folder


def _extra(data_home, hooks=True, kinds=True, **more):
    e = dict(MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2", XDG_DATA_HOME=str(data_home), **more)
    if hooks:
        e["MACE_GUI_TEST_HOOKS"] = "1"
    if kinds:
        e.update(MACE_GUI_TEST_BUILDER_KINDS=FAKE, PYTHONPATH=str(GUI_DIR))
    return e


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldapi")
    root, xdg, data = H.examples_copy(tmp), tmp / "xdg", tmp / "xdgdata"
    shutil.copyfile(DIAMOND, root / DIAMOND_REL)
    _install(data, "ketcher")
    _install(data, "epinet", tamper="stub.js")
    extra = _extra(data)
    proc, base, _ = H.start_server(root, xdg, **extra)
    yield {"base": base, "root": root, "xdg": xdg, "data": data, "extra": extra, "proc": proc}
    proc.terminate()
    proc.wait(timeout=15)


def _get(base, route, **kw):
    return U.req(base, "api/" + route, **kw)


def _post(base, route, body, **kw):
    return U.post(base, "api/" + route, body, **kw)


def _done(base, st, r, timeout=120):
    """A route's answer: at once (200), or its task's result after a 202 (waited through guiharness)."""
    if st == 200:
        return r
    assert st == 202, (st, r)
    tid = r["task"]["id"]
    seen = {}

    def look():
        st2, _, r2 = _get(base, f"tasks/{tid}/result")
        seen["last"] = (st2, r2)
        assert st2 in (200, 409), (st2, r2)
        return r2 if st2 == 200 else None
    out = H._poll(look, timeout)
    assert out, seen.get("last")
    return out


def _imported(base, name):
    st, _, r = _get(base, f"test/imported?name={name}")
    assert st == 200, r
    assert r["name"] == name
    return r["imported"]


def _cap(base):
    st, _, m = _get(base, "builder/manifest")
    assert st == 200, m
    return m["gui"]["asset_cap"]


def _child(extra, xdg, code):
    """`code`'s printed JSON, computed in a child process with the server's environment."""
    r = subprocess.run([sys.executable, "-c", code], cwd=str(H.REPO_ROOT), env=H.env(xdg, **extra),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def _diamond_structure(root):
    """The served diamond as the server reads it (structures.read_structure, server._atoms_of)."""
    import warnings
    from mace.core.structure import Structure
    from mace.gui import server, structures
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = structures.read_structure(root / DIAMOND_REL)
    atoms = server._atoms_of(data["cell"], data["frac"], data["numbers"], tuple(data["pbc"]), data.get("cart"))
    src = server._Source(atoms, Path(DIAMOND_REL).stem, "path", Path(DIAMOND_REL).name, None, payload=data)
    return src, Structure.from_ase(atoms, pbc=tuple(bool(p) for p in atoms.pbc))


def _expected_record(root, kind_id, values):
    """The record of the same build made in this process through the registry (the one path, BK7), with
    the source named as the server names a served file (its relative path and sha256)."""
    import mace.builder as B
    _, s = _diamond_structure(root)
    ref = {"path": DIAMOND_REL, "sha256": hashlib.sha256((root / DIAMOND_REL).read_bytes()).hexdigest()}
    built = B.run(B.get(kind_id), source=s, values=values, source_ref=ref, surface="gui")
    return built, json.loads(json.dumps(built.info["record"].to_dict()))


# --- BK1 / BK85: startup imports, the aliases' documents ----------------------------------------------

def test_bk1_mace_gui_startup_imports_no_builder(tmp_path):
    root, data = H.examples_copy(tmp_path), tmp_path / "xdgdata"
    proc, base, _ = H.start_server(root, tmp_path / "xdg", **_extra(data, kinds=False))
    try:
        assert U.req(base, "")[0] == 200
        assert _get(base, "boot")[0] == 200
        assert _get(base, "resources")[0] == 200
        assert _imported(base, "mace.builder") is False
        assert _imported(base, "mace.gui.builder_routes") is False
        st, _, r = _post(base, "build/supercell", {"source": {"path": "structures/MgO.cif"}, "params": {"matrix": M2},
                                                   "preview": True})
        if st == 503:
            pytest.skip(r["error"])            # no ase for this Python: the builders need it
        assert st == 200, r
        # the alias builds through mace.builder.cell (PB-A2's shim, X1b-08): true only after a build
        assert _imported(base, "mace.builder") is True
        assert _imported(base, "mace.gui.builder_routes") is False
        assert _get(base, "builder/manifest")[0] == 200
        assert _imported(base, "mace.gui.builder_routes") is True
    finally:
        proc.terminate()
        proc.wait(timeout=15)


# today's provenance keys of a build from a served file: server.py _provenance at 510c0301 (parent, op,
# params, label, and parent_sha256 for a path source)
ALIAS_KEYS = {"parent", "op", "params", "label", "parent_sha256"}
ALIASES = [("supercell", {"matrix": M2}), ("slab", {"hkl": [1, 1, 1], "layers": 4}),
           ("defect", {"kind": "vacancy", "site": 0}), ("standardize", {"kind": "primitive"}),
           ("symmetrize", {"symprec": 1e-3}), ("identity", {})]


@needs_ase
@pytest.mark.parametrize("kind,params", ALIASES, ids=[a[0] for a in ALIASES])
def test_bk85_alias_documents_have_no_build_key(served, kind, params):
    base = served["base"]
    st, _, r = _post(base, f"build/{kind}", {"source": {"path": DIAMOND_REL}, "params": params})
    r = _done(base, st, r)
    doc = r.get("session") or {}
    prov = doc["doc_meta"]["provenance"] if doc else None
    if prov is None:                                   # a held view-only result (none of these sizes)
        pytest.fail(f"{kind}: expected a session, got {sorted(r)}")
    assert set(prov) == ALIAS_KEYS, sorted(prov)
    assert prov["op"] == kind


@needs_ase
def test_bk85_run_route_adds_the_record(served):
    base, root = served["base"], served["root"]
    values = {"supercell.matrix": M2}
    st, _, r = _post(base, "builder/run/cell.supercell", {"source": {"path": DIAMOND_REL}, "params": values})
    assert st == 200, r
    prov = r["session"]["doc_meta"]["provenance"]
    built, record = _expected_record(root, "cell.supercell", values)
    assert prov["build"] == record
    assert set(prov) == ALIAS_KEYS | {"build"}
    # the same atoms as today's alias: both call mace.builder.cell.supercell (BK12)
    st2, _, alias = _post(base, "build/supercell", {"source": {"path": DIAMOND_REL}, "params": {"matrix": M2}})
    assert st2 == 200, alias
    a, b = r["session"], alias["session"]
    assert a["numbers"] == b["numbers"] and a["cell"] == b["cell"] and a["frac"] == b["frac"]


@needs_ase
def test_supercell_estimate_is_the_one_body(served):
    """X1b-08: /api/build/supercell's estimate and /api/builder/run's both come from cell._supercell_estimate."""
    base, root = served["base"], served["root"]
    from mace.builder import cell
    from mace.gui import server
    src, _ = _diamond_structure(root)
    want = cell._supercell_estimate(**server._source_arrays(src),
                                    **server.BUILD_KINDS["supercell"].args(src, {"matrix": M2}))
    st, _, alias = _post(base, "build/supercell", {"source": {"path": DIAMOND_REL}, "params": {"matrix": M2},
                                                   "preview": True})
    assert st == 200, alias
    assert alias["estimate"] == json.loads(json.dumps(want))
    st, _, r = _post(base, "builder/run/cell.supercell", {"source": {"path": DIAMOND_REL},
                                                          "params": {"supercell.matrix": M2}, "preview": True})
    assert st == 200, r
    assert r["estimate"]["n_atoms"] == want["n"] and r["estimate"]["cell"] == want["cell"]
    assert r["n"] == want["n"]


@needs_ase
def test_slab_through_run_is_2d(served):
    """FIX-PB-A2(b) is in the base: cell.slab builds a 2D Structure, and the document is that structure
    through Structure.to_ase(vacuum=GUI_BOX_VACUUM_A) (CORE I3)."""
    import numpy as np
    from mace.builder.base import GUI_BOX_VACUUM_A
    base, root = served["base"], served["root"]
    values = {"slab.hkl": [1, 1, 1], "slab.layers": 4}
    st, _, r = _post(base, "builder/run/cell.slab", {"source": {"path": DIAMOND_REL}, "params": values})
    assert st == 200, r
    s = r["session"]
    built, record = _expected_record(root, "cell.slab", values)
    assert built.structure.periodicity == 2
    assert s["pbc"] == [True, True, False]
    assert s["doc_meta"]["provenance"]["build"] == record
    atoms = built.structure.to_ase(vacuum=GUI_BOX_VACUUM_A)
    assert s["numbers"] == [int(z) for z in atoms.numbers]
    assert np.allclose(s["cell"], atoms.cell[:], atol=1e-9)
    assert np.allclose(s["cart"], atoms.positions, atol=1e-9)


# --- BK14 / BK85a: pool kinds, unknown sizes, outlines, refusals ----------------------------------

@needs_ase
def test_pool_kind_preview_and_build_are_pool_tasks(served):
    base = served["base"]
    for preview in (True, False):
        st, _, r = _post(base, "builder/run/test.fakepool", {"params": {}, "preview": preview, "wait": 0})
        assert st == 202, r
        assert r["task"]["kind"] == "builder.run.test.fakepool"
        out = _done(base, st, r)
        if preview:
            assert out["n"] == 2 and out["preview"]["packed"] == 1     # H2, by construction
        else:
            s = out["session"]
            assert s["numbers"] == [1, 1] and s["pbc"] == [False, False, False]
            assert json.loads(s["doc_meta"]["provenance"]["build"]["recipe"])["kind"] == "test.fakepool"


@needs_ase
def test_unknown_size_is_a_pool_task_without_outline(served):
    base = served["base"]
    st, _, r = _post(base, "builder/run/test.fakenoest", {"params": {}, "preview": True, "wait": 0})
    assert st == 202, r
    assert r["task"]["kind"] == "builder.run.test.fakenoest"
    out = _done(base, st, r)
    assert "outline_only" not in out and out["n"] == 2


def _task(base, tid):
    st, _, r = _get(base, "tasks")
    assert st == 200, r
    return next(t for t in r["tasks"] if t["id"] == tid)


@needs_ase
def test_a_newer_pool_preview_supersedes_the_older(served):
    """REV-W19 finding 14: typing in a pool kind's dialog queues one preview per keystroke; the newer one
    for the same kind and document cancels the older (tasks.submit's ``supersede``), another document's
    stays. Every compute slot is held by test sleepers first, so the previews wait in the queue."""
    base = served["base"]
    st, _, gate = _get(base, "test/gate")
    assert st == 200, gate
    sleepers = []
    try:
        for _ in range(gate["cap"]):
            st, _, r = _post(base, "test/task", {"job": "sleep", "seconds": 60, "steps": 60, "wait": 0})
            assert st == 202, r
            sleepers.append(r["task"]["id"])
        assert H._poll(lambda: _get(base, "test/gate")[2]["running"] >= gate["cap"], 60)
        body = {"params": {}, "preview": True, "wait": 0}
        first = _post(base, "builder/run/test.fakepool", dict(body, doc="doc-A"))[2]["task"]["id"]
        other = _post(base, "builder/run/test.fakepool", dict(body, doc="doc-B"))[2]["task"]["id"]
        assert _task(base, first)["state"] == "queued"
        st, _, newer = _post(base, "builder/run/test.fakepool", dict(body, doc="doc-A"))
        assert st == 202, newer
        old = H._poll(lambda: (lambda t: t if t["state"] == "canceled" else None)(_task(base, first)), 30)
        assert old and old["message"] == "superseded" and old["superseded"], old
        assert _task(base, other)["state"] == "queued"
    finally:
        for tid in sleepers:
            _post(base, f"tasks/{tid}/cancel", {})
    assert _done(base, 202, newer)["n"] == 2
    assert _done(base, 202, {"task": {"id": other}})["n"] == 2


@needs_ase
def test_preview_above_preview_max_is_an_outline(served):
    import numpy as np
    from mace.gui import server
    base, root = served["base"], served["root"]
    big = [[7, 0, 0], [0, 7, 0], [0, 0, 7]]
    src, s = _diamond_structure(root)
    n = int(round(np.linalg.det(big))) * s.n_sites          # det(M) copies of the cell (hand count)
    assert n > server.PREVIEW_MAX
    st, _, r = _post(base, "builder/run/cell.supercell", {"source": {"path": DIAMOND_REL},
                                                          "params": {"supercell.matrix": big}, "preview": True})
    assert st == 200, r
    assert r["outline_only"] is True and r["n"] == n and "preview" not in r


@needs_ase
def test_refusals_are_400_with_their_list(served):
    base = served["base"]
    bad = [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
    st, _, alias = _post(base, "build/supercell", {"source": {"path": DIAMOND_REL}, "params": {"matrix": bad}})
    assert st == 400
    st, _, r = _post(base, "builder/run/cell.supercell", {"source": {"path": DIAMOND_REL},
                                                          "params": {"supercell.matrix": bad}})
    assert st == 400, r
    assert r["error"] == alias["error"] == r["refusals"][0]["reason"]          # one text on both routes (BK8)
    from mace.builder import deps
    st, _, r = _post(base, "builder/run/cell.supercell", {"params": {"supercell.matrix": M2}})
    assert st == 400 and r["error"] == deps.NO_SOURCE.format(kind="Supercell"), r
    from mace.gui import server
    huge = [[30, -30, 0], [30, 30, 0], [0, 0, 30]]           # det 54,000 copies of 8 atoms: above the limit
    st, _, r = _post(base, "builder/run/cell.supercell", {"source": {"path": DIAMOND_REL},
                                                          "params": {"supercell.matrix": huge}})
    assert st == 400 and str(server.MAX_BUILD_ATOMS) not in r["error"] and f"{server.MAX_BUILD_ATOMS:,}" in r["error"]
    assert U.req(base, "api/builder/run/nosuch.kind", data={})[0] == 404


@needs_ase
def test_a_refused_pool_preview_leaves_the_pool_for_the_next(served):
    """BUILDER_UX_AUDIT.md §2 issue 1 (S1): a refusal raised in a pool worker (an RDKit kind refusing a
    partial SMILES) broke the GUI's process pool, and every later preview failed. It answers as the
    in-process route refuses (400 with its list), and the next pool preview still runs."""
    import bld_fake_kinds as A4
    base = served["base"]
    for _ in range(2):
        st, _, r = _post(base, "builder/run/test.fakerefuse", {"params": {}, "preview": True, "wait": 60})
        assert st == 400 and r["error"] == A4.REFUSE_TEXT, (st, r)
        assert [x["reason"] for x in r["refusals"]] == [A4.REFUSE_TEXT]
        st, _, ok = _post(base, "builder/run/test.fakepool", {"params": {}, "preview": True, "wait": 60})
        assert _done(base, st, ok)["n"] == 2


@needs_ase
def test_seeded_preview_then_build_are_equal(served):
    base = served["base"]
    st, _, p = _post(base, "builder/run/test.fakeseed", {"params": {}, "preview": True})
    assert st == 200, p
    seed = p["seed"]
    assert isinstance(seed, int)
    st, _, b = _post(base, "builder/run/test.fakeseed", {"params": {"seed": seed}})
    assert st == 200, b
    st, _, b2 = _post(base, "builder/run/test.fakeseed", {"params": {"seed": seed}})
    prov = dict(map(tuple, b["session"]["doc_meta"]["provenance"]["build"]["provenance"]))
    prov2 = dict(map(tuple, b2["session"]["doc_meta"]["provenance"]["build"]["provenance"]))
    assert prov["fingerprint"] == prov2["fingerprint"]
    assert b["seed"] == seed and json.loads(b["session"]["doc_meta"]["provenance"]["build"]["recipe"])["seed"] == seed
    # the preview's atoms are the build's (the preview is the same run with the same seed)
    import numpy as np
    from mace.gui import cache
    _, frac, numbers = cache.unpack_arrays(p["preview"])
    assert [int(z) for z in numbers] == b["session"]["numbers"]
    assert np.allclose(frac, b["session"]["frac"], atol=1e-9)


@needs_ase
def test_report_kind_answers_its_report(served):
    base, root = served["base"], served["root"]
    _, s = _diamond_structure(root)
    st, _, r = _post(base, "builder/run/test.fakereport", {"source": {"path": DIAMOND_REL}, "params": {}})
    assert st == 200, r
    assert r["report"] == {"n_atoms": s.n_sites, "periodicity": 3}
    assert "session" not in r and "held" not in r


@needs_ase
def test_on_finish_runs_in_the_server_under_the_lock(served):
    from mace.gui import dbwriters
    base, root = served["base"], served["root"]
    owner = "Builder Fake finish"                       # BK58: "Builder " + kind.title
    st, _, pool = _get(base, "test/pool")
    server_pid = pool["server_pid"]
    st, _, r = _post(base, "builder/run/test.fakefinish", {"params": {}, "db": "materials.db"})
    assert st == 200, r
    assert r["on_finish"] == {"owner": owner, "pid": server_pid, "locked": True,
                              "db": str((root / "materials.db").resolve())}
    held = {}

    def hold():
        held["answer"] = _post(base, "builder/run/test.fakefinish", {"params": {"fakefinish.hold_s": 6},
                                                                     "db": "materials.db"})
    t = threading.Thread(target=hold)
    t.start()
    try:
        H._poll(lambda: _get(base, "db/stamp?path=materials.db")[2].get("building") == owner, 30)
        st, _, busy = _post(base, "builder/run/test.fakefinish", {"params": {}, "db": "materials.db"})
        assert st == 409, busy
        assert busy["error"] == str(dbwriters.WriterBusy(owner))
    finally:
        t.join(60)
    assert held["answer"][0] == 200, held["answer"]
    # REV-W17 finding 17: db names an existing materials database inside the served folder, not hidden
    (root / "notadb.db").write_text("not a database\n")
    (root / ".hiddendb").mkdir(exist_ok=True)
    shutil.copyfile(root / "materials.db", root / ".hiddendb" / "materials.db")
    for bad in ("../x.db", "new.db", "notadb.db", ".hiddendb/materials.db", "structures"):
        st, _, r = _post(base, "builder/run/test.fakefinish", {"params": {}, "db": bad})
        assert st == 400 and "on_finish" not in r, (bad, st, r)
    assert not (root / "new.db").exists()


@needs_ase
def test_enumerating_kind_is_a_job_task(served):
    base = served["base"]
    st, _, r = _post(base, "builder/run/test.fakeenum", {"params": {}, "out": "jobs/fake1"})
    assert st == 202, r
    assert r["task"]["kind"] == "builder.job.test.fakeenum"
    st, _, r = _post(base, "builder/run/test.fakeenum", {"params": {}, "out": "../outside"})
    assert st == 400, r
    # REV-W17 finding 16: the job folder is confined before the job runs (hidden, or hidden through a link)
    root = served["root"]
    (root / ".linkedjobs").mkdir(exist_ok=True)
    if not (root / "linkjobs").is_symlink():
        (root / "linkjobs").symlink_to(root / ".linkedjobs", target_is_directory=True)
    for bad in (".git/x", ".mace/x", "linkjobs/x"):
        st, _, r = _post(base, "builder/run/test.fakeenum", {"params": {}, "out": bad})
        assert st == 400 and "hidden" in r["error"], (bad, st, r)
    assert not (root / ".git").exists() and not (root / ".mace" / "x").exists()
    assert list((root / ".linkedjobs").iterdir()) == []
    st, _, r = _post(base, "builder/run/test.fakeenum", {"params": {}})
    assert st == 400, r


# --- BK65: the job listing ---------------------------------------------------------------------------

def _job_folder(folder):
    folder.mkdir(parents=True)
    job = {"schema": "mace.builder.job/1", "id": "x", "kind": "test.fakeenum", "status": "running", "count": 2}
    (folder / "job.json").write_text(json.dumps(job))
    lines = [json.dumps({"i": i, "token": f"t{i}"}, sort_keys=True, separators=(",", ":")) + "\n" for i in range(2)]
    (folder / "index.jsonl").write_text("".join(lines) + '{"i":2,"tok')     # a partial last line (BK61)
    return job


def test_jobs_listing_route(served):
    base, root = served["base"], served["root"]
    job = _job_folder(root / "jobs" / "hand")
    jid = hashlib.sha256(os.path.realpath(str(root / "jobs" / "hand")).encode()).hexdigest()[:12]
    st, _, r = _get(base, f"builder/jobs/{jid}?path=jobs/hand")
    assert st == 200, r
    assert r == {"job": job, "lines": [{"i": 0, "token": "t0"}, {"i": 1, "token": "t1"}], "total": 2}
    st, _, r = _get(base, f"builder/jobs/{jid}?path=jobs/hand&offset=1&limit=1")
    assert r["lines"] == [{"i": 1, "token": "t1"}] and r["total"] == 2
    from mace.builder import jobs
    assert _get(base, f"builder/jobs/{jid}?path=jobs/hand&limit={jobs.MAX_LIMIT + 1}")[0] == 400
    st, _, r = _get(base, "builder/jobs/0123456789ab")
    assert st == 404 and r["error"] == "unknown job 0123456789ab"
    assert _get(base, f"builder/jobs/0123456789ab?path=jobs/hand")[0] == 404          # the id is not this folder's
    assert _get(base, f"builder/jobs/{jid}?path=../outside")[0] == 403
    # REV-W17 nit 27: a corrupt job.json or index line is a 400 (the server's ValueError answer), not a 500
    for name, job_text, index_text in (("badjob", "{not json", ""), ("badline", json.dumps(job), "{oops\n")):
        folder = root / "jobs" / name
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(job_text)
        (folder / "index.jsonl").write_text(index_text)
        bid = hashlib.sha256(os.path.realpath(str(folder)).encode()).hexdigest()[:12]
        st, _, r = _get(base, f"builder/jobs/{bid}?path=jobs/{name}")
        assert st == 400 and r["error"], (name, st, r)


# --- BK26 / BK27 / BK28: the manifest and the form route ----------------------------------------------

def test_manifest_is_the_registry_manifest(served):
    base, xdg, extra = served["base"], served["xdg"], served["extra"]
    st, _, m = _get(base, "builder/manifest")
    assert st == 200, m
    gui = m.pop("gui")
    # token_urlsafe(32): 32 random bytes as about 43 base64 characters (Python's secrets documentation)
    assert gui["asset_prefix"] == "builder-assets/" and len(gui["asset_cap"]) >= 40
    # the registry's manifest less the academic-only choices (BK70: the one listing filter, cli.listed_manifest)
    code = ("import json; from mace.gui import builder_routes as R; import mace.builder as B; "
            "from mace.builder.cli import listed_manifest as L; "
            "print(json.dumps({'route': L(R.registry().manifest(include_hidden=True)), "
            "'default': L(B.manifest(include_hidden=True))}))")
    want = _child(extra, xdg, code)
    assert m == want["route"]
    ids = [k["id"] for k in m["kinds"]]
    fake = [k for k in ids if k.startswith("test.fake")]
    assert fake and "test.identity" in ids                         # hidden kinds with test hooks (BK28)
    assert {**m, "kinds": [k for k in m["kinds"] if k["id"] not in fake]} == want["default"]


def test_test_kinds_need_the_test_hooks(tmp_path):
    root, data, xdg = H.examples_copy(tmp_path), tmp_path / "xdgdata", tmp_path / "xdg"
    extra = _extra(data, hooks=False)
    proc, base, _ = H.start_server(root, xdg, **extra)
    try:
        st, _, m = _get(base, "builder/manifest")
        assert st == 200, m
        m.pop("gui")
        want = _child(extra, xdg, "import json, mace.builder as B; from mace.builder.cli import listed_manifest as L; "
                                  "print(json.dumps(L(B.manifest())))")
        assert m == want
        assert not [k["id"] for k in m["kinds"] if k["id"].startswith("test.")]
        assert U.req(base, "api/builder/run/test.fakepool", data={"params": {}})[0] == 404
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def test_form_lists_academic_choices_only_when_asked(served):
    base = served["base"]

    def offered(show):
        body = {"values": {}}
        if show is not None:
            body["show_academic"] = show
        st, _, form = _post(base, "builder/form/test.fakeacad", body)
        assert st == 200, form
        assert form["host"] == "builder" and form["subject"]["kind"] == "test.fakeacad"
        field = next(f for f in form["fields"] if f["key"] == "fakeacad.model")
        return [c["value"] for c in field["choices"]]
    assert offered(None) == ["plain"] and offered(False) == ["plain"]
    assert offered(True) == ["plain", "tagged"]
    st, _, r = _post(base, "builder/run/test.fakeacad", {"params": {"fakeacad.model": "tagged"}, "preview": True})
    if st == 503:
        pytest.skip(r["error"])
    assert st == 200, r                                   # validates without the flag (X1b-02)


# --- BK25: setup -------------------------------------------------------------------------------------

def _ack(xdg, name):
    from mace.utils import license_ack
    return license_ack.read(name, directory=Path(xdg) / "mace" / "licenses", filename=f"{name}.json")


def test_setup_route(served):
    base, xdg = served["base"], served["xdg"]
    from mace.builder import licenses
    st, _, r = _post(base, "builder/setup/nosuch", {"accept": True})
    assert st == 404 and r["error"] == "no setup for nosuch"
    st, _, r = _post(base, "builder/setup/epinet", {})
    assert st == 409, r
    lic = r["license"]
    assert lic["component"] == "epinet" and lic["license"] == licenses.COMPONENTS["epinet"].license
    assert lic["statement"] == licenses.texts_for("epinet")["statement"].format(license=lic["license"])
    assert _ack(xdg, "epinet") is None
    st, _, r = _post(base, "builder/setup/epinet", {"accept": True, "wait": 60})
    assert st == 422, r                                   # the hook refused: no academic acknowledgment
    assert _ack(xdg, "epinet") is None
    st, _, r = _post(base, "builder/setup/epinet", {"accept": True, "accept_academic": True, "wait": 60})
    assert st == 200 and r["rc"] == 0, r
    rec = _ack(xdg, "epinet")
    assert rec["how"] == "gui" and rec["acknowledged_utc"][:10] == datetime.now(timezone.utc).strftime("%Y-%m-%d")
    st, _, r = _post(base, "builder/setup/ketcher", {"accept": True, "wait": 60})
    assert st == 200 and r["rc"] == 0 and "nothing to fetch" in r["output"], r


# --- BK86: the asset path ----------------------------------------------------------------------------

def _raw(base, path, method="GET", headers=None):
    """One request with the path sent exactly as given (no client-side normalization)."""
    u = urlsplit(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    c.request(method, u.path + path, headers=headers or {})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, body


def test_asset_capability_path(served):
    base, data = served["base"], served["data"]
    cap = _cap(base)
    st, h, body = _raw(base, f"builder-assets/ketcher/{cap}/index.html")       # no token, no cookie
    assert st == 200, body
    assert body == (STUB / "index.html").read_bytes()
    assert h["content-type"].startswith("text/html")
    assert h["x-content-type-options"] == "nosniff"
    assert "set-cookie" not in h
    u = urlsplit(base)
    assert h["content-security-policy"] == ASSET_CSP.format(connect=f"{u.netloc}{u.path}builder-assets/ketcher/{cap}/")
    assert h["access-control-allow-origin"] == "null"
    # a Host that is no CSP host source ([::1]): the whole origin, still without a cookie
    st, h6, _ = _raw(base, f"builder-assets/ketcher/{cap}/index.html", headers={"Host": f"[::1]:{u.port}"})
    assert st == 200 and h6["content-security-policy"] == ASSET_CSP.format(connect="'self'")
    st, h, body = _raw(base, f"builder-assets/ketcher/{cap}/stub.wasm")
    assert st == 200 and h["content-type"] == "application/wasm" and body == b"\0asm\x01\0\0\0"
    assert _raw(base, f"builder-assets/ketcher/{cap}/stub.js")[1]["content-type"].startswith("text/javascript")
    for bad in ("wrong" + cap[5:], ""):
        assert _raw(base, f"builder-assets/ketcher/{bad}/index.html")[0] == 403, bad
    assert _raw(base, "builder-assets/ketcher/")[0] == 403
    for path in ("../manifest.json", "manifest.json", "%2e%2e/manifest.json", "/etc/passwd", "README", "nosuch.js",
                 "./index.html", "index.html%00"):
        assert _raw(base, f"builder-assets/ketcher/{cap}/{path}")[0] == 404, path
    assert _raw(base, f"builder-assets/nosuch/{cap}/index.html")[0] == 404
    assert _raw(base, f"builder-assets/ase/{cap}/index.html")[0] == 404            # not an asset component
    # epinet's stub.js was changed after its manifest was written: the whole tool is refused
    assert _raw(base, f"builder-assets/epinet/{cap}/index.html")[0] == 404
    assert _raw(base, f"builder-assets/epinet/{cap}/stub.wasm")[0] == 404
    # only GET: a POST falls through to the session check
    assert _raw(base, f"builder-assets/ketcher/{cap}/index.html", method="POST")[0] == 403


def test_asset_set_up_later_then_changed_is_refused(tmp_path):
    root, data = H.examples_copy(tmp_path), tmp_path / "xdgdata"
    proc, base, _ = H.start_server(root, tmp_path / "xdg", **_extra(data, kinds=False))
    try:
        cap = _cap(base)
        assert _raw(base, f"builder-assets/ketcher/{cap}/stub.js")[0] == 404          # not set up yet
        folder = _install(data, "ketcher")                                            # set up while it runs
        assert _raw(base, f"builder-assets/ketcher/{cap}/stub.js")[0] == 200
        with open(folder / "worker.js", "ab") as fh:
            fh.write(b"\n")
        assert _raw(base, f"builder-assets/ketcher/{cap}/worker.js")[0] == 404
        assert _raw(base, f"builder-assets/ketcher/{cap}/stub.js")[0] == 404
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.mark.gui
@pytest.mark.guismoke
@pytest.mark.parametrize("browser", ["firefox", "chromium"])
def test_asset_stub_runs_wasm_and_a_worker_in_its_sandbox(served, browser):
    """BK86: the framed stub loads its .wasm (fetch + instantiateStreaming) and starts a Worker under the
    asset policy, and the page checks event.source and the message shape."""
    base = served["base"]
    drv = H.firefox() if browser == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, base)
        cap = drv.execute_script("return fetch('api/builder/manifest').then(r => r.json()).then(m => m.gui.asset_cap)")
        drv.execute_script("""
            window.__bldStub = null;
            const f = document.createElement('iframe');
            f.id = 'bld-asset-stub';
            f.setAttribute('sandbox', 'allow-scripts');
            window.addEventListener('message', (e) => {
              const d = e.data;
              if (e.source === f.contentWindow && d && d.type === 'mace-builder-asset-stub'
                  && typeof d.wasm === 'boolean' && typeof d.worker === 'boolean') window.__bldStub = d;
            });
            f.src = arguments[0];
            document.body.appendChild(f);
        """, f"builder-assets/ketcher/{cap}/index.html")
        rep = H.wait(drv, "return window.__bldStub", 60)
        assert rep["wasm"] is True and rep["worker"] is True, rep
        assert rep["errors"] == [], rep
    finally:
        drv.quit()
