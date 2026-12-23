"""The input of a queued or running job is not written over, for every code, on each route that can replace it.

A real `mace gui` with the fake SLURM (tests/fake_slurm.py). Write input makes the input of each case (CRYSTAL
``.d12``, Quantum ESPRESSO ``.pwi``, LAMMPS ``.lmp``) from the suite's diamond; then its job is queued or running, and
Write input with Overwrite, Save as over it (its check and the save) and File History's restore are refused with the
job named and leave the file's bytes as they are. Once the job has left the queue the same Write input replaces it."""
import json
import os
import shutil
import time

import pytest

import guiharness as H
import submit_util as SU

pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
pytest.importorskip("spglib", reason="mace convert reads the CIF with spglib")

DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
CASES = [(code, state) for code in ("crystal", "qe", "lammps") for state in ("PENDING", "RUNNING")]
SUFFIX = {"crystal": ".d12", "qe": ".pwi", "lammps": ".lmp"}
EDIT = b"# a line of the user's own\n"


class Case:
    def __init__(self, srv, code, state, jid):
        self.srv, self.code, self.state, self.jid = srv, code, state, jid
        self.cif = f"dia_{code}_{state.lower()}.cif"
        shutil.copyfile(DIAMOND, srv.root / self.cif)
        self.json_text = None
        st, r = self.write()
        assert st == 200, r
        (self.rel,) = [w for w in r["written"] if w.endswith(SUFFIX[code])]
        self.path = srv.root / self.rel

    def write(self):
        """Write input with Overwrite: Setup's CRYSTAL pane (setup/save), or the pane of the other codes."""
        if self.code != "crystal":
            return self.srv.task_result(self.srv.req("api/setup/code/write", {
                "selection": {"code": self.code, "calc_type": "SP"}, "values": {}, "path": self.cif,
                "overwrite": True, "wait": 120}))
        source = {"source": {"path": self.cif}, "calc_type": "SP"}
        if self.json_text is None:
            st, r = self.srv.task_result(self.srv.req("api/setup/run", {**source, "wait": 120}))
            assert st == 200, r
            self.json_text = r["json_text"]
        return self.srv.task_result(self.srv.req("api/setup/save", {
            **source, "overwrite": True, "json_text": self.json_text, "write_decks": True}))

    def reason(self):
        stem = self.path.stem
        if self.state == "RUNNING":
            return f"{stem} is running with this deck (job {self.jid}). Save As a new name, or cancel the job first."
        return (f"{stem} is queued (job {self.jid}); it reads this deck when it starts. Save As a new name, or cancel "
                "the job first.")


def _listed(srv):
    """The job ids of the server's own queue answer, read now: it asks squeue at most once per 10 s, by the age of the
    answer it keeps in its cache folder, so the kept answer is taken away first."""
    for kept in (srv.tmp / "xdg" / "cache" / "mace" / "cluster").rglob("ownjobs.json"):
        kept.unlink()
    st, _, r = srv.req("api/jobs?refresh=1")
    assert st == 200, r
    return {j["id"] for j in r["jobs"]}


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("running_input")
    (tmp / "site.toml").write_text("")
    (tmp / "pseudo").mkdir()
    srv = SU.Served(tmp, {"sacct": {}}, MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"))
    try:
        cases = {}
        for k, (code, state) in enumerate(CASES):
            c = cases[code, state] = Case(srv, code, state, str(801 + k))
            c.path.write_bytes(c.path.read_bytes() + EDIT)
            assert c.write()[0] == 200 and EDIT not in c.path.read_bytes()       # free: replaced, a history entry kept
            c.path.write_bytes(c.path.read_bytes() + EDIT)
        for c in cases.values():
            srv.fake.add_record(id=c.jid, name=c.path.stem, state=c.state, user=SU.USER, workdir=str(c.path.parent))
        assert _listed(srv) == {c.jid for c in cases.values()}
        yield srv, cases
    finally:
        srv.stop()
        for p in [tmp / "pseudo", *(tmp / "pseudo").rglob("*")]:       # the unpacked families are read-only
            p.chmod(0o755 if p.is_dir() else 0o644)


@pytest.mark.parametrize("code, state", CASES)
def test_no_route_replaces_the_input_of_a_queued_or_running_job(served, code, state):
    srv, cases = served
    c = cases[code, state]
    before = c.path.read_bytes()
    assert before.endswith(EDIT)
    # Write input
    st, r = c.write()
    assert st != 200 and c.reason() in json.dumps(r), (st, r)
    assert c.path.read_bytes() == before
    # Save as over it: the dialog's check, then the save itself
    st, _, r = srv.req("api/write/check?path=" + c.rel)
    assert st == 200 and r["protected"] == c.reason(), r
    st, _, s = srv.req("api/edit/open", {"path": c.cif})
    assert st == 200, s
    st, _, r = srv.req("api/structure/save", {"session": s["session"], "path": c.rel, "format": "cif", "overwrite": True})
    assert st == 409 and r["protected"] and r["error"] == c.reason(), (st, r)
    # File History: Restore
    st, _, h = srv.req("api/history?path=" + c.rel)
    assert st == 200 and h["entries"] and h["protected"] == c.reason(), h
    st, _, r = srv.req("api/history/restore", {"id": h["entries"][0]["id"], "path": c.rel, "expected": h["file"]})
    assert st == 409 and r["error"] == c.reason(), (st, r)
    assert c.path.read_bytes() == before


def test_the_input_is_written_once_the_job_has_left_the_queue(served):
    srv, cases = served
    for c in cases.values():
        srv.fake.remove_record(c.jid)
    assert _listed(srv) == set()
    for c in cases.values():
        assert c.write()[0] == 200 and EDIT not in c.path.read_bytes(), c.rel


@pytest.mark.parametrize("state, jid", [("RUNNING", "851"), ("PENDING", "852")])
def test_every_input_of_the_job_s_name_is_kept(served, state, jid):
    """A folder with X.d12, X.d3, X.pwi and X.lmp: the queue does not say which one job X reads, so all are kept (Move to
    Trash keeps them all too: file_routes.in_use). Another name, and a file that does not exist yet, stay free."""
    srv, _ = served
    d = srv.root / f"mixed_{state.lower()}"
    d.mkdir()
    for name in ("X.d12", "X.d3", "X.pwi", "X.lmp", "Y.pwi", "Z.d12"):
        (d / name).write_text("an input\n")
    srv.fake.add_record(id=jid, name="X", state=state, user=SU.USER, workdir=str(d))
    srv.fake.add_record(id=str(int(jid) + 10), name="Z", state=state, user=SU.USER, workdir=str(d))
    assert {jid, str(int(jid) + 10)} <= _listed(srv)
    got = {n: srv.req(f"api/write/check?path={d.name}/{n}")[2]["protected"]
           for n in ("X.d12", "X.d3", "X.pwi", "X.lmp", "Y.pwi", "Z.d12", "Z.pwi")}
    assert got["Y.pwi"] is None and got["Z.pwi"] is None, got
    # one of four: the sentence does not say that the job reads this file; Z has one input
    may = "is running (job %s) and may read this file" if state == "RUNNING" else \
        "is queued (job %s) and may read this file when it starts"
    want = f"A job named X {may % jid}. Save As a new name, or cancel the job first."
    assert {got[n] for n in ("X.d12", "X.d3", "X.pwi", "X.lmp")} == {want}, got
    assert got["Z.d12"].startswith("Z is running with this deck" if state == "RUNNING" else "Z is queued"), got
    assert f"(job {int(jid) + 10})" in got["Z.d12"], got


def test_a_new_input_beside_a_running_job_s_deck_is_written(served):
    """Setup writes a new X.d3 while job X runs X.d12 (a new X.pwi is free too); once there, the X.d3 is kept as well."""
    srv, _ = served
    d = srv.root / "fresh"
    d.mkdir()
    shutil.copyfile(H.EXAMPLES / "outputs" / "Si_sp.out", d / "Si_sp.out")
    f9 = d / "Si_sp.f9"
    f9.write_bytes(b"\0" * 4096)
    old = time.time() - 3600
    os.utime(f9, (old, old))                                    # a finished run's wavefunction
    source = {"source": {"path": "fresh/Si_sp.out"}, "calc_type": "BAND"}
    st, r = srv.task_result(srv.req("api/setup/run", {**source, "wait": 120}))
    assert st == 200 and r["deck_name"].endswith(".d3"), r
    name = r["deck_name"][:-len(".d3")]
    deck = d / f"{name}.d12"
    deck.write_text("the running job's deck\n")
    srv.fake.add_record(id="871", name=name, state="RUNNING", user=SU.USER, workdir=str(d))
    assert "871" in _listed(srv)
    assert srv.req(f"api/write/check?path=fresh/{name}.d12")[2]["protected"].startswith(f"{name} is running with this deck")

    def d3():
        return srv.task_result(srv.req("api/setup/save", {**source, "json_text": r["json_text"], "overwrite": True,
                                                          "write_decks": True}))
    st, w = d3()
    assert st == 200 and f"fresh/{name}.d3" in w["written"], w
    may = f"A job named {name} is running (job 871) and may read this file."
    before = (d / f"{name}.d3").read_bytes()
    st, w = d3()
    assert st != 200 and may in json.dumps(w), w                # there now: kept, as X.d12 is
    assert (d / f"{name}.d3").read_bytes() == before and deck.read_text() == "the running job's deck\n"
    assert srv.req(f"api/write/check?path=fresh/{name}.pwi")[2]["protected"] is None
