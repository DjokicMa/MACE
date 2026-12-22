"""No route of MACE GUI, and no poll of its own, opens a file that a database names outside the open folder or in a
hidden folder. Not from a list of readers: a hook in the server, its workers and the commands it starts sees each read
(recorded_reads.py), and every route the server's dispatch names is called with a database whose recorded paths (runs,
inputs, scripts, work folders, the files of stored arrays, references, parents, a workflow's steps) all point at files
there. Each of those files holds a word and numbers of its own, which no answer may hold either."""
import ast
import http.client
import json
import re
import shutil
import sqlite3
import threading
import urllib.parse
from pathlib import Path

import pytest

import guiharness as H
import recorded_reads as R
import submit_util as SU
from helpers import copy_database
from test_mag_parent_record_api import AFM, NIO_CIF
from test_uxr2_FIX14_hidden_reads_api import ROUTES
from test_uxr2_TRK2_jobs_api import _until

GUI = H.REPO_ROOT / "mace" / "gui"
#: routes this test does not call, or that answer only with a refusal here, and why
NOT_CALLED = {
    "events": "read for the whole test (_listen)", "shutdown": "ends the server, as the end of the test does",
    "update/check": "asks the network for a newer MACE", "update/choose": "needs a newer MACE that update/check found",
    "mlip/fetch": "downloads a model", "mlip/install": "installs packages", "mlip/plan": "plans mlip/install",
    "mlip/record": "records an install", "install/python/plan": "plans an install", "install/python/run": "installs packages",
    "install/withdraw": "withdraws a recorded license", "builder/setup/": "installs a Builder tool",
    "builder/acknowledge/": "records a license", "managed/": "only a server that another computer's connection started",
    "cluster/job/live": "asks the scheduler about a job of one's own that runs",
    "POST db/x/example": "unpacks the shipped example suite in the checkout",
}

#: routes this test calls, whose answer here is a refusal, and why; they read the file they are asked for
REFUSED = {
    "analysis/rcsr/import": "needs RCSR's own net file", "anim/encode": "needs the frames a browser draws",
    "anim/frame": "needs the frames a browser draws", "anim/result": "needs the frames a browser draws",
    "builder/jobs/": "needs a Builder job of its own folder",
    "phonopy/collect": "needs phonopy's own forces", "phonopy/data": "needs a collected displacement set",
    "tau/fit": "needs three finished strained outputs",
}

#: a walk of the open folder itself (its own names, no recorded path): no file is opened
WALKS = {"gui/submit.py:_file_names": "the names before and after a submit, to list the files that it made"}


#: a ``mace`` command that may open the folder's database
COMMAND = re.compile(r"mace_cli (?:--no-banner )?(analyze|submit|run|recover|workflow)\b")
#: ... and those of them that open none: a displacement set's forces (the route refuses a set that names a run
#: elsewhere), what ``mace run`` would do, and the check of a new workflow's settings, in a scratch folder
NO_DATABASE = re.compile(r" analyze phonopy | run .*--dry-run| workflow --spec \S*/wfcheck-")


def served_routes():
    """Every route the server's dispatch compares ``route`` with (server.py and the modules it hands a route to), and
    the names of their GET_ROUTES and POST_ROUTES. A route the page sends a name in (``tasks/<id>``) ends with "/"."""
    got = set()

    def texts(node):
        return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for f in sorted(GUI.glob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        prefix, var = {"builder_routes.py": ("builder/", "sub"), "cluster_api.py": ("cluster/", "route")}.get(
            f.name, ("", "route"))
        editor = {id(x) for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef) and fn.name.startswith("_edit_route")
                  for x in ast.walk(fn)}
        for n in ast.walk(tree):
            names = set()
            if isinstance(n, ast.Compare) and isinstance(n.left, ast.Name) and n.left.id == var:
                names = set().union(*(texts(c) for c in n.comparators))
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "startswith" \
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == var and n.args:
                names = {t for t in texts(n.args[0]) if t.endswith("/")}
            elif isinstance(n, (ast.Assign, ast.AugAssign)):
                to = n.targets[0] if isinstance(n, ast.Assign) else n.target
                if isinstance(to, ast.Name) and to.id in ("GET_ROUTES", "POST_ROUTES"):
                    names = {t for t in texts(n.value)}
                    got |= names
                    continue
            got |= {("edit/" if id(n) in editor else prefix) + t for t in names}
    whole = {r for r in got if not r.endswith("/")}
    return {r for r in got if not r.startswith("test/") and r
            and not (r.endswith("/") and any(w.startswith(r) for w in whole))}


class App(SU.Served):
    """The served folder with its databases elsewhere, and what the hook saw."""

    def __init__(self, tmp, made, away):
        self.away = away / R.AWAY if away.name != R.AWAY else away
        self.away.mkdir(parents=True)
        root = tmp / "proj"
        self.marks = R.fill(made, root, self.away)
        hook, log = R.hook(tmp)
        self.reads = R.Reads(log)
        self.leaks, self.ok, self.seen, self.text = {}, set(), {}, []
        self.refused = {}
        super().__init__(tmp, {"sacct": {}}, MACE_SITE_CONFIG="none", PYTHONPATH=str(hook),
                         MACE_GUI_ROOTS=str(tmp))
        self.db = root / "materials.db"
        self.gen = self.req("api/info")[2]["root_gen"]
        self.processes, self.started = [], []

    def note(self, what):
        for event, path, frames in self.reads.new():
            if event == "start":
                self.processes.append(path)
                self.started.append((path, *frames.split(" ", 1)))
            elif event == "refused":
                self.refused.setdefault(what, set()).add(f"{path} [{frames}]")
            elif not (event == "os.scandir" and frames.split(" > ")[-1] in WALKS):
                self.leaks.setdefault(what, set()).add(f"{event} {path.split(R.AWAY)[-1]} [{frames}]")

    def call(self, method, route, data, what=None):
        """One call, to the end of its task: its answer. What it read, and what it answered of the files, is kept."""
        what = what or f"{method} {route}"
        if method == "GET":
            r = self.req(f"api/{route}?" + urllib.parse.urlencode(data, doseq=True))
        else:
            r = self.req(f"api/{route}", {"root_gen": self.gen, **data})
        st, doc = r[0], r[2]
        for _ in range(3):                      # an answer that is a task: its result
            if st == 202 and isinstance(doc, dict) and "task" in doc:
                st, doc = self.task_result((st, None, doc))
        if isinstance(doc, dict) and isinstance(doc.get("task"), dict) and doc["task"].get("state") in ("queued", "running"):
            st, doc = self.task_result((202, None, doc))
        text = doc if isinstance(doc, str) else doc.decode("utf-8", "replace") if isinstance(doc, bytes) else json.dumps(doc)
        self.seen.setdefault(route, set()).add((st, text[:160] if st >= 400 else ""))
        if st < 400 and "unknown API route" not in text:
            self.ok.add(route)
        self.note(what)
        for f in self.marks.in_text(text):
            self.leaks.setdefault(what, set()).add(f"answer: {f.split(R.AWAY)[-1]}")
        return st, doc


def _listen(app):
    """The event stream (``events``), for the whole test: its text is an answer too."""
    at = urllib.parse.urlsplit(app.base)

    def run():
        try:
            c = http.client.HTTPConnection(at.netloc, timeout=600)
            c.request("GET", at.path + "api/events", headers={"X-MACE-Token": H.TOKEN})
            r = c.getresponse()
            while True:
                line = r.readline()
                if not line:
                    return
                app.text.append(line.decode("utf-8", "replace"))
        except OSError:
            return
    threading.Thread(target=run, daemon=True).start()


def _rows(db):
    return [(c, m) for c, m in R.sql(db, "SELECT calc_id, material_id FROM calculations")]


def _pages(app):
    """The pages of a database, of each of its materials and calculations, and of a file that a row names."""
    db, rows = "materials.db", _rows(app.db)
    for route in ("db", "db/page", "db/count", "db/stats", "db/props", "db/stamp", "db/x/calcs"):
        app.call("GET", route, {"path": db})
    for fmt in ("csv", "json"):
        app.call("GET", "db/export", {"path": db, "format": fmt})
    for mid in sorted({m for _c, m in rows}):
        for route in ("db/material", "db/x/material", "db/x/summary"):
            app.call("GET", route, {"path": db, "id": mid})
    names = [n for n, in R.sql(app.db, "SELECT DISTINCT property_name FROM property_arrays")]
    for cid, _mid in rows:
        app.call("GET", "db/x/calc", {"path": db, "calc": cid})
        for kind in ("band", "dos", "transport", "modes", "map", "xfac", "scf", "geometry"):
            app.call("GET", "db/x/plot", {"path": db, "calc": cid, "kind": kind}, f"GET db/x/plot {kind}")
        for name in names:
            if R.sql(app.db, "SELECT 1 FROM property_arrays WHERE calc_id = ? AND property_name = ?", cid, name):
                app.call("GET", "db/x/plot", {"path": db, "calc": cid, "kind": "array", "name": name}, "GET db/x/plot array")
        for scope in ("run", "material"):
            app.call("GET", "properties/run", {"db": db, "calc": cid, "scope": scope}, "GET properties/run of a row")
        for name, in R.sql(app.db, "SELECT DISTINCT property_name FROM properties WHERE calc_id = ?", cid)[:4]:
            app.call("GET", "properties/value", {"db": db, "calc": cid, "name": name})
        app.call("GET", "properties/frames", {"path": "gone.lammpstrj", "db": db, "calc": cid})
        app.call("GET", "properties/frames/compare", {"path": "gone.lammpstrj", "db": db, "calc": cid, "i": 0, "j": 1})
    app.call("GET", "db/x/compare", {"path": db, "calcs": ",".join(c for c, _m in rows[:4])})


#: the files of the folder that rows name or that lie beside them
HERE = ("here/sp/diamond_sp.out", "here/sp/diamond_sp.d12", "here/band/diamond_band.out", "here/band/diamond_band.d3",
        "here/phonon/diamond_phonon_band.out")


def _asked(app):
    """Each row of the catalog of routes that take a path, with its own data and with the files that rows name."""
    afm = next((app.root / "here/afm2").glob("*.out")).relative_to(app.root).as_posix()
    shutil.copy(app.root / "here/band/diamond_band.out", app.root / "here" / "other.out")
    R.unpack(R.SUITE / "2-dense-3d/diamond/BAND", app.root / "drawn")               # a band whose DOS is elsewhere
    R.sql(app.db, "UPDATE calculations SET output_file = REPLACE(output_file, '/here/band/', '/drawn/'), input_file = "
                  "REPLACE(input_file, '/here/band/', '/drawn/') WHERE output_file LIKE '%/here/band/%'")
    files = (*HERE, afm, "drawn/diamond_band.out", "drawn/diamond_band.BAND.DAT")
    for method, route, data, params, _w in ROUTES:
        if {route, f"{route.rsplit('/', 1)[0]}/", f"{method} {route}"} & set(NOT_CALLED):
            continue
        app.call(method, route, data)
        for p in params:
            reads = not route.startswith("files/") and p.split(".")[-1] in ("path", "a", "band", "deck_rel", "parent",
                                                                            "representative")
            for f in files if reads else ():
                asked = json.loads(json.dumps(data))
                at = asked
                for part in p.split(".")[:-1]:
                    at = at[part]
                at[p.split(".")[-1]] = [f, f] if isinstance(at.get(p.split(".")[-1]), list) else f
                app.call(method, route, asked)
    for f in files:
        for route in ("bands", "dos", "properties/compute", "properties/references", "properties/run", "db/material"):
            app.call("GET", route, {"path": f, "db": "materials.db", "wait": 60, "id": "x"})
        for prop in ("formation_energy", "reaction_energy", "magnetic_ordering_energy"):
            app.call("POST", "properties/references", {"path": f, "db": "materials.db", "property": prop,
                                                       "references": {}, "wait": 60})
    for kind in ("bandos", "band", "dos"):
        body = {"kind": kind, "paths": ["drawn/diamond_band.BAND.DAT"], "cols": 1, "format": "svg"}
        app.call("GET", "gallery/pane", {"kind": kind, "path": "drawn/diamond_band.BAND.DAT"}, "GET gallery/pane of a row")
        app.call("POST", "gallery/export", body, "POST gallery/export of a row")
        app.call("POST", "gallery/csv", body)
        app.call("POST", "gallery/collect", {"kind": kind, "source": {"type": "db", "db": "materials.db"}})


#: runs of the suite for the routes that read one kind of file (they are in the folder, in no row)
KINDS = {"FREQ": "2-dense-3d/diamond/FREQ", "TRANSPORT": "2-dense-3d/diamond/TRANSPORT",
         "CHARGE": "2-dense-3d/diamond/CHARGE+POTENTIAL", "ORBITALS": "2-dense-3d/diamond/ORBITALS",
         "ELASTIC": "2-dense-3d/diamond/ELASTIC", "DOSS": "2-dense-3d/diamond/DOSS", "NiO": "2-dense-3d/NiO/MAGNETIC/NiO/AFM-2",
         "OPT": "2-dense-3d/diamond/OPT", "QE": "qe/2-dense-3d/diamond/SP", "BUILT": "builder/cell/mgo-supercell"}


def _kinds(app):
    """A path route that answered no file so far gets the kinds' files, until it answers one."""
    for name, src in KINDS.items():
        R.unpack(R.SUITE / src, app.root / "kinds" / name)
    (app.root / "kinds" / "p.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (app.root / "kinds" / "j.sh").write_text(R.JOB.format("j"))
    (app.root / "kinds" / "slurm-801.o").write_text("slurmstepd: error: x\nJob started\n")
    files = [f.relative_to(app.root).as_posix() for f in sorted((app.root / "kinds").rglob("*")) if f.is_file()]
    for method, route, data, params, _w in ROUTES:
        if route in app.ok or route.startswith("files/") or {route, f"{method} {route}"} & set(NOT_CALLED):
            continue
        for f in files if params else ():
            asked = json.loads(json.dumps(data))
            for p in params:
                at = asked
                for part in p.split(".")[:-1]:
                    at = at[part]
                if p.split(".")[-1] not in ("db", "folder", "dir", "kappa_l"):
                    at[p.split(".")[-1]] = f
            if "wait" in asked:
                asked["wait"] = 60
            app.call(method, route, asked)
            if route in app.ok:
                break
    cube = next(f for f in files if f.endswith("DENS.CUBE"))
    _st, freq = app.call("GET", "freq", {"path": "kinds/FREQ/diamond_freq.out"})
    app.call("GET", "freq/mode", {"path": "kinds/FREQ/diamond_freq.out", "k": 4})
    _st, vol = app.call("GET", "volume", {"path": cube})
    app.call("GET", "volume/grid", {"key": vol.get("grid_key") or (vol.get("meta") or {}).get("grid_key", "x")})
    for route in ("volume/combine", "volume/save"):
        _task(app, route, {"paths": [cube, cube], "coefficients": [1, -1], "name": "y.CUBE"})
    for i in (4, 1):
        app.call("GET", "orbitals/grid", {"path": next(f for f in files if f.endswith(".molden")), "k": 1, "mo": i})


def _task(app, route, body, what=None):
    return app.call("POST", route, {"wait": 60, **body}, what)


def _jobs(app):
    """The Submit dialog, the Jobs panel, a recovery and a poll."""
    for f in ("top.d12", "here/sp/diamond_sp.d12"):
        app.call("POST", "cluster/estimate", {"deck_rel": f, "cores": 4})
        app.call("GET", "submit/suggest", {"path": f})
    for where in ("slurm", "local"):
        st, p = _task(app, "submit/preview", {"targets": ["top.d12"], "where": where,
                                               "options": {"cores": 1} if where == "local" else {}},
                      f"POST submit/preview {where}")
        if st == 200 and p.get("preview_id"):
            app.call("POST", "submit/run", {"preview_id": p["preview_id"], "confirm_duplicate": True}, f"POST submit/run {where}")
    app.call("GET", "jobs", {"refresh": 1})
    app.call("GET", "jobs/recent", {})
    for body in ({"all": True}, {"ids": ["801"]}):
        st, p = _task(app, "jobs/recover/preview", body)
        if st == 200:
            _task(app, "jobs/recover/run", {"preview_id": p["preview_id"], "include_stale": True})
    for route in ("jobs/cancel", "jobs/release"):
        app.call("POST", route, {"ids": ["803"]})
    own = [str(x["id"]) for x in app.fake.load()["records"]][:1] or ["803"]
    app.call("GET", "cluster/job", {"id": own[0]})
    app.call("POST", "cluster/job/close", {"id": own[0]})
    _task(app, "properties/extract", {"path": "here/sp/diamond_sp.out", "db": "materials.db"})
    _task(app, "db/build/preview", {"folder": "here", "db": "materials.db"})
    _task(app, "db/build", {"folder": "here", "db": "materials.db", "confirm": True})


def _plans(app):
    """The workflows, batches and displacement sets of the folder that name a file or a database elsewhere."""
    for wid in R.PLANS.values():
        at = {"folder": "plans", "id": wid}
        app.call("GET", "workflow/list", {"folder": "plans"})
        app.call("GET", "workflow/status", at)
        for action in ("pause", "resume"):
            app.call("POST", "workflow/control", {**at, "action": action}, f"POST workflow/control {action} of a plan")
        _task(app, "workflow/process", at)
        app.call("GET", "workflow/clone", at)
        _task(app, "workflow/recover/preview", at)
    app.call("GET", "phonopy/sets", {"dir": "phonons"})
    for name in ("set_away", "set_here"):
        app.call("GET", "phonopy/status", {"dir": f"phonons/{name}"})
        _task(app, "phonopy/collect", {"dir": f"phonons/{name}", "check": True})


def _workflow(app):
    """A workflow whose steps are recorded elsewhere: finished, failed, running, and a TAU step."""
    text = (R.SUITE / "2-dense-3d/diamond/OPT/diamond_opt.d12").read_text()
    (app.root / "wf").mkdir()
    names = ("dia0", "dib0", "dic0", "did0")
    for n in names:
        (app.root / "wf" / f"{n}.d12").write_text(text)
    draft = {"inputs": {"type": "d12", "files": [f"wf/{n}.d12" for n in names]}, "label": "acts", "template": "opt_sp",
             "sequence": ["OPT", "SP"], "steps": {}, "execution": {"max_jobs": 40}}
    app.call("GET", "workflow/templates", {})
    app.call("POST", "workflow/inputs", {"targets": draft["inputs"]["files"], "type": "d12"})
    app.call("POST", "workflow/defaults", {"draft": draft})
    app.call("POST", "workflow/step-form", {"draft": draft, "step": "SP_2", "wait": 60})
    st, prev = _task(app, "workflow/preview", {"draft": draft, "ui_draft": {}})
    assert st == 200 and prev["code"] == 0, prev
    st, res = _task(app, "workflow/run", {"preview_id": prev["preview_id"]})
    assert st == 200 and res["code"] == 0, res
    wid = res["workflow_id"]
    db = app.root / "wf" / f".mace_context_{wid}" / "materials.db"
    plan = next((app.root / "wf" / "workflow_configs").glob("workflow_plan_*.json"))
    doc = json.loads(plan.read_text())
    doc["workflow_sequence"] = ["OPT", "SP", "TAU", "TRANSPORT"]
    plan.write_text(json.dumps(doc))
    with sqlite3.connect(db) as c:
        c.row_factory = sqlite3.Row
        rows = c.execute("SELECT * FROM calculations ORDER BY material_id").fetchall()
        assert len(rows) == 4
        for row, status in zip(rows, ("completed", "failed", "running", "completed")):
            at = app.away / "wf" / Path(row["input_file"]).stem
            at.mkdir(parents=True)
            run = at / Path(row["input_file"]).name
            shutil.copy(row["input_file"], run)
            out = (app.away / "runs/opt/diamond_opt.out").read_text()
            run.with_suffix(".out").write_text(R.FAILED.format("wf") if status == "failed" else out if status == "completed"
                                               else "\n".join(out.split("\n")[:3000]))
            run.with_suffix(".sh").write_text(R.JOB.format("wf"))
            for f in at.iterdir():
                app.marks.mark(f)
            if status != "running":
                app.fake.remove_record(row["slurm_job_id"])
            c.execute("UPDATE calculations SET status = ?, completed_at = '2026-10-15T08:00:00', input_file = ?, output_file = ?, "
                      "job_script = ?, work_dir = ?, error_type = ? WHERE calc_id = ?",
                      (status, str(run), str(run.with_suffix(".out")), str(run.with_suffix(".sh")), str(at),
                       "memory_error" if status == "failed" else None, row["calc_id"]))
        tau = app.away / "wf" / "tau"
        tau.mkdir()
        (tau / "tau_summary.json").write_text(json.dumps({"used_fs": 1, "computed_fs": 1, "axis": "x", "carrier": "electrons",
                                                          "reason": "dummy"}))
        (tau / "tau_group.json").write_text(json.dumps({"members": []}))
        for f in tau.iterdir():
            app.marks.mark(f)
        first = dict(rows[0], calc_id="tau_1", calc_type="TAU", status="submitted", slurm_job_id="899", work_dir=str(tau),
                     input_file=str(tau / "t.d12"), output_file=str(tau / "t.out"),
                     settings_json=json.dumps({"workflow_id": wid, "workflow_calc_type": "TAU"}))
        c.execute(f"INSERT INTO calculations ({', '.join(first)}) VALUES ({', '.join('?' * len(first))})", tuple(first.values()))
        bad = rows[1]["calc_id"]
    c.close()
    app.note("the test's own")
    app.leaks.pop("the test's own", None)
    at = {"folder": "wf", "id": wid}
    app.call("GET", "workflow/list", {})
    app.call("GET", "workflow/status", {**at, "eta": 1})
    app.call("GET", "workflow/clone", at)
    app.call("GET", "db/x/calcs", {"path": f"wf/.mace_context_{wid}/materials.db"})
    # the workflows' poll, which no request asks for: a visible Jobs panel, and two rounds of its watcher
    app.call("POST", "settings", {"settings": {"cluster.pollSeconds": 30}})
    app.call("GET", "jobs", {"refresh": 1})
    app.clear_calls()
    polled = _until(lambda: len(app.calls("squeue")) >= 1, 90)
    assert polled
    app.call("GET", "workflow/list", {}, "the poll")
    st, p = _task(app, "workflow/recover/preview", {**at, "calc_id": bad})
    if st == 200:
        _task(app, "workflow/recover/run", {"preview_id": p["preview_id"], "include_stale": True})
    _task(app, "workflow/process", at)
    for action in ("pause", "resume", "cancel"):
        _task(app, "workflow/control", {**at, "action": action}, f"POST workflow/control {action}")
    app.call("GET", "tasks", {})


def _rest(app):
    """The routes that neither a database's pages nor the catalog of path routes hold."""
    cif, here = {"path": "structures/MgO.cif"}, {"path": "here/sp/diamond_sp.out"}
    for route in ("boot", "info", "files", "settings", "templates", "resources", "tasks", "cluster/overview", "cluster/jobs",
                  "cluster/limits", "cluster/nodes", "cluster/reservations", "cluster/software", "elastic/modes",
                  "phonopy/info", "phonopy/sets", "submit/capabilities", "site/settings"):
        app.call("GET", route, {})
    app.call("GET", "files", {"dir": "here/sp"})
    for f in ("here/sp/diamond_sp.d12", "here/band/diamond_band.d3"):
        app.call("GET", "phonopy/sets", {"dir": f})
    _task(app, "submit/site-check", {"kind": "both", "no_sbatch": True})
    app.call("POST", "site/edit", {"action": "init"})
    app.call("POST", "install/recheck", {})
    app.call("POST", "cluster/fit", {"cpus": 4, "mem_per_cpu": "4G", "time": "01:00:00"})
    app.call("POST", "tau/estimate", {"c": 1, "m_star": 0.3, "e1": 5})
    _task(app, "batch/scan", {"folder": "here", "filter": "followup", "followup_type": "BAND", "recursive": True})
    st, plan = _task(app, "batch/plan", {"folder": "structures", "files": ["structures/MgO.cif"], "calc": "SP",
                                         "template_answers": {}, "overrides": {}})
    if st == 200:
        at = {"batch_id": plan["batch_id"], "rel": "structures/MgO.cif"}
        app.call("GET", "batch/deck", at)
        app.call("GET", "batch/diff", {**at, "against": "default"})
        _task(app, "batch/write", {"batch_id": plan["batch_id"], "name": "b1"})
    deck = json.loads((R.SUITE / "2-dense-3d/NiO/MAGNETIC/cif2d12_options.json").read_text())["configuration"]
    _task(app, "deck/preview", {"structure": "structures/MgO.cif", "mode": "cif2d12", "json": deck})
    app.call("POST", "deck/save", {"name": "w.json", "mode": "cif2d12", "json": deck})
    # the file operations on a folder of their own, and the version a save keeps
    app.call("POST", "files/mkdir", {"dir": "structures", "name": "own"})
    shutil.copy(app.root / "structures" / "MgO.cif", app.root / "structures" / "own" / "a.cif")
    app.call("POST", "files/rename", {"path": "structures/own/a.cif", "name": "b.cif"})
    app.call("POST", "files/move", {"paths": ["structures/own/b.cif"], "to": "here"})
    for again in (True, False):
        app.call("POST", "files/trash", {"paths": ["here/b.cif"]})
        _st, trash = app.call("GET", "files/trash", {})
        ids = [x["id"] for x in trash.get("items", [])]
        app.call("POST", "files/restore" if again else "files/trash/empty", {"ids": ids})
    cube = [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
    for source in (cif, here):
        _task(app, "build/supercell", {"source": source, "params": {"matrix": cube}, "preview": True})
        for route in ("defect/info", "symmetrize/sweep", "symmetry/compute"):
            _task(app, route, {"source": source})
        _task(app, "structure/export", {"source": source, "format": "cif"})
        _task(app, "build/supercell", {"source": source, "params": {"matrix": cube}})
        # a cell over the editor's limit is held for the page
        _st, held = _task(app, "build/supercell", {"source": source, "params": {
            "matrix": [[14, 0, 0], [0, 14, 0], [0, 0, 14]]}})
        if held.get("held"):
            app.call("GET", "held", {"id": held["held"]})
        for route in ("held/claim", "held/release"):
            app.call("POST", route, {"ids": [str(held.get("held"))]})
        st, doc = app.call("POST", "edit/open", source)
        assert st == 200, doc
        app.call("GET", "edit/state", {"session": doc["session"]})
        _st, after = app.call("POST", "edit/op", {"session": doc["session"], "base_rev": doc["rev"], "op": "delete",
                                                  "args": {"indices": [0]}})
        app.call("POST", "edit/jump", {"session": doc["session"], "index": 0, "base_rev": after.get("rev")})
        app.call("POST", "symmetry", {"numbers": [12], "frac": [[0, 0, 0]], "cell": [[4, 0, 0], [0, 4, 0], [0, 0, 4]]})
        for route in ("clean_accept", "clean_discard"):
            _st, now = app.call("GET", "edit/state", {"session": doc["session"]})
            _st, got = _task(app, "clean", {"session": doc["session"], "base_rev": now.get("rev"), "method": "springs"})
            app.call("POST", f"edit/{route}", {"session": doc["session"], "base_rev": now.get("rev"),
                                               "proposal_id": got.get("proposal_id")})
        _st, now = app.call("GET", "edit/state", {"session": doc["session"]})
        app.call("POST", "edit/clean", {"session": doc["session"], "base_rev": now.get("rev")})
        app.call("POST", "edit/deck_preview", {"session": doc["session"], "name": "x.cif", "mode": "cif2d12", "json": deck})
        name = Path(source["path"]).stem
        app.call("POST", "edit/save_cif", {"session": doc["session"], "name": f"{name}_a.cif", "mode": "p1"})
        for _twice in range(2):
            _st, saved = app.call("POST", "structure/save", {"session": doc["session"], "path": f"{name}_b.cif",
                                                             "overwrite": True})
        _st, past = app.call("GET", "history", {"path": f"{name}_b.cif"})
        for v in past.get("versions", past.get("entries", []))[:1]:
            app.call("GET", "history/file", {"id": v["id"]})
            app.call("POST", "history/restore", {"id": v["id"], "path": f"{name}_b.cif", "expected": saved.get("file")})
        app.call("POST", "edit/close", {"session": doc["session"]})
    app.call("POST", "edit/new", {"cellpar": [4, 4, 4, 90, 90, 90], "sites": [{"element": "Mg", "frac": [0, 0, 0]}], "name": "n"})
    app.call("POST", "edit/from_structure", {"name": "m", "cell": [[4, 0, 0], [0, 4, 0], [0, 0, 4]], "numbers": [12],
                                             "frac": [[0, 0, 0]], "pbc": [True, True, True]})
    _st, drawn = app.call("GET", "plot", {"path": "drawn/diamond_band.BAND.DAT"}, "GET plot of a row")
    app.call("GET", "plot-image", {"key": drawn.get("key"), "name": (drawn.get("images") or ["x"])[0]})
    _st, listed = app.call("GET", "tasks", {})
    for t in listed.get("tasks", [])[:3]:
        app.call("GET", f"tasks/{t['id']}/result", {}, "GET tasks/")
        app.call("POST", f"tasks/{t['id']}/remove", {}, "POST tasks/")


def _kept(app):
    """A connection kept over Open Folder: its next request has the new folder's rule, so a file of the folder left is
    elsewhere now. The new folder's database names one there: the "graphite" that a formation energy may refer to."""
    left, other = app.root / f"{R.AWAY}-left", app.tmp / "other"
    R.unpack(R.SUITE / "2-dense-3d/diamond/SP", other / "sp")
    copy_database(app.db, other / "materials.db")
    R.replace_paths(other / "materials.db", str(app.root / "here" / "sp"), str(other / "sp"))
    R.replace_paths(other / "materials.db", str(app.away / "runs" / "freq"), str(left))
    R.sql(other / "materials.db", "DELETE FROM properties WHERE property_name = 'reference_runs'")
    at = urllib.parse.urlsplit(app.base)
    kept = http.client.HTTPConnection(at.netloc, timeout=300)

    def ask(route, **query):
        kept.request("GET", f"{at.path}api/{route}?" + urllib.parse.urlencode(query), headers={"X-MACE-Token": H.TOKEN})
        r = kept.getresponse()
        text = r.read()
        assert r.status in (200, 202), (route, r.status, text[:300])
        return r.status
    ask("info")
    st, doc = app.call("POST", "open-folder", {"path": str(other)})
    assert st == 200, doc
    app.note("POST open-folder")
    R.unpack(R.SUITE / "2-dense-3d/diamond/FREQ", left)
    for _ in range(5):                      # 202: still computed; asked again, it answers from the finished job
        if ask("properties/compute", path="sp/diamond_sp.out", db="materials.db", wait=60) == 200:
            break
    app.note("a kept connection after Open Folder")


def _orderings(app):
    """What MACE writes by way of a private folder of its own (hidden, or outside the open folder): a follow-up of a run
    of a magnetic study, written alone and in a batch, and a study written from a structure."""
    for f in [R.SUITE / "2-dense-3d/NiO/MAGNETIC/NiO", *(R.SUITE / "2-dense-3d/NiO/MAGNETIC/NiO").iterdir()]:
        if f.is_dir():
            R.unpack(f, app.root / "study" / f.relative_to(R.SUITE / "2-dense-3d/NiO/MAGNETIC"))
    (app.root / "study" / "cell.cif").write_text(NIO_CIF)
    outs = [f.relative_to(app.root).as_posix() for f in sorted((app.root / "study/NiO").glob("AFM-*/*.out"))]
    assert len(outs) >= 2
    made = []
    for source, calc, answers in ((outs[0], "SP", None), ("study/cell.cif", "OPT", AFM)):
        body = {"source": {"path": source}, "calc_type": calc, **({"answers": answers, "host": "setup"} if answers else {})}
        st, r = _task(app, "setup/run", body)
        assert st == 200 and r.get("json_text") and not r.get("save_blocked"), r
        st, r = _task(app, "setup/save", {"source": {"path": source}, "calc_type": calc, "json_text": r["json_text"],
                                          "write_decks": True, **({"layout": "own"} if answers else {})})
        assert st == 200 and r["code"] == 0 and r["written"], r
        made += r["written"]
    st, plan = _task(app, "batch/plan", {"folder": "study/NiO", "files": outs[:2], "calc": "SP", "template_answers": {},
                                         "overrides": {}})
    assert st == 200, plan
    st, r = _task(app, "batch/write", {"batch_id": plan["batch_id"], "name": "b2"})
    assert st == 200, r
    pointers = [p for p in app.root.joinpath("study").rglob("magnetic_ordering.json")
                if not any(x.startswith(".") for x in p.relative_to(app.root).parts)]
    assert pointers, made
    for p in pointers:                      # each names its study and its parent from the folder it was moved to
        for entry in json.loads(p.read_text())["inputs"].values():
            for key in ("study_file", "carried_from"):
                assert not entry.get(key) or (p.parent / entry[key]).is_file(), (p, key, entry)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    pytest.importorskip("ase", reason="the walk builds, edits and converts structures with ASE")
    return R.extracted(tmp_path_factory.mktemp("made"))


@pytest.mark.parametrize("where", ["outside", "hidden"])
def test_no_route_reads_a_file_a_database_names_elsewhere(made, tmp_path, where):
    app = App(tmp_path, made, tmp_path if where == "outside" else tmp_path / "proj" / ".hidden")
    _listen(app)
    try:
        _pages(app)
        _jobs(app)
        _workflow(app)
        _plans(app)
        _asked(app)
        _kinds(app)
        _rest(app)
        _kept(app)
    finally:
        app.stop()
        app.note("the end")
        report = "\n".join(f"{k}:\n    " + "\n    ".join(sorted(v)) for k, v in sorted(app.leaks.items()))
        (tmp_path / "report.txt").write_text(report)
    for f in app.marks.in_text("".join(app.text)):
        app.leaks.setdefault("events", set()).add(f"answer: {f}")
    (tmp_path / "report.txt").write_text(report + "\n\n" + "\n".join(app.processes) + "\n\n" + "\n".join(
        f"{r}: {sorted(v)[:3]}" for r, v in sorted(app.seen.items()) if r not in app.ok))
    assert app.refused, "the rule was not seen to refuse anything"
    assert not app.leaks, f"{len(app.leaks)} calls read files elsewhere:\n{report}"
    seen = "\n".join(app.processes)                # the hook is in the server, a worker and the commands it starts
    assert [w for w in (" gui ", "multiprocessing", " submit ", " recover ", " workflow ", " analyze ", " plotting ")
            if w not in seen] == [], seen
    # each command that opens a database has the rule from the server that starts it (a command of its own drops it)
    server = str(app.proc.pid)
    ours = [(line, rule) for line, parent, rule in app.started if parent == server and COMMAND.search(line)
            and not NO_DATABASE.search(line)]
    assert {COMMAND.search(line)[1] for line, _r in ours} >= {"analyze", "submit", "recover", "workflow"}, ours
    bare = sorted({line.split("mace_cli ")[-1] for line, rule in ours if rule != "rule"})
    assert not bare, "started without the folder's rule:\n" + "\n".join(bare)
    called = app.ok | set(REFUSED) | {f"{'/'.join(r.split('/')[:k])}/" for r in app.ok for k in (1, 2) if r.count("/") >= k}
    refused = {r: sorted(app.seen.get(r, ["not called"]))[:2] for r in served_routes() - called - set(NOT_CALLED)}
    assert not refused, f"routes without an answer here: call them, or name them in NOT_CALLED with the reason: {refused}"
    assert not {r.split(" ")[-1] for r in NOT_CALLED} - served_routes(), "NOT_CALLED names a route that is gone"


def test_the_rule_refuses_nothing_of_a_folder_that_names_only_its_own_files(made, tmp_path):
    """The other side of the test above: the same walk, where every file named lies in a plain folder of the open one.
    The rule refuses no path: neither one that a file names, nor one in the folders MACE itself keeps or works in
    (``.mace_context_<id>``, a deck's or a batch's private folder, a preview's copy, the trash)."""
    app = App(tmp_path, made, tmp_path / "proj")
    try:
        for walk in (_pages, _jobs, _workflow, _plans, _asked, _orderings, _rest):
            walk(app)
    finally:
        app.stop()
        app.note("the end")
        report = "\n".join(f"{k}:\n    " + "\n    ".join(sorted(v)) for k, v in sorted(app.refused.items()))
        (tmp_path / "report.txt").write_text(report)
        print(report)
    assert not app.refused, f"{len(app.refused)} calls were refused a file of the folder:\n{report}"
