"""The Builder's run route for an enumerating kind and a pool build's work folder (BUILDER §8 BK59-BK66, §12.1,
BK85; the Enumerate panel's server half), through the real `mace gui` child process and its pool workers, no
browser:
- ``run/<kind>`` with ``preview: true`` on an enumerating kind answers its estimate (the count, exact or a bound,
  the time and the disk, the large-run question) with its first candidates and the seed, and writes nothing;
- the job route with a job folder and that seed writes the same candidates first; above the large-run thresholds
  it waits for ``confirm``; a folder that holds this job offers Resume (the refusal's fix) and ``resume: true``
  continues it; a folder that holds another job says so; a refusal names the folder as it was given;
- a saved candidate's record is its job's candidate record (BK66);
- a pool build's ``out`` is its work folder (``ctx.work_dir``): with the server's current folder read-only a pool
  kind that keeps its work files there (this module's test kind, as Packmol's: a temporary folder in
  ``ctx.work_dir``) builds, and Box of Molecules does where Packmol is installed; nothing is left in that folder.

This module is also the server's test kinds module for that case (MACE_GUI_TEST_BUILDER_KINDS, with
MACE_GUI_TEST_HOOKS=1): KINDS adds the hidden pool kind ``test.workdir``.

Sources of the expected values (V2):
- benzene's isomer counts with identical substituents, known from chemistry: one substituent 1 isomer, two 3
  (ortho, meta, para), so up to 2 groups F on its six H: 1 + 3 = 4 candidates (PB-E2a's table, where each is
  also derived by Burnside and a brute-force oracle, tests/test_bld_enumerate_groups.py); the benzene written
  here is a regular hexagon (C-C 1.39 Å, C-H 1.09 Å) with its H in ring order after the six C, so H7 and H8 are
  ortho, H7 and H9 meta, H7 and H10 para;
- the labels by PB-E2a's rule (its hand-off): ``<group><site + 1>`` joined by "-", candidates k = 1..max in
  pair-lexicographic order, each class named by its smallest member: F7; F7-F8, F7-F9, F7-F10;
- 3D, 2D, 1D: every H of HKUST-1's primitive cell (Fm-3m: all 24 alike), of 2 x 2 chair graphane (8 alike) and
  the two H of one polyacetylene cell are one orbit each, so up to 1 group gives 1 candidate (HKUST-1, graphane)
  and up to 2 groups on the chain's two H give 1 + 1 = 2 (PB-E2a's counts; the structures are that test file's
  own builders);
- the large-run threshold from the server's environment (MACE_BUILDER_LARGE_COUNT=3, set here): 4 > 3 is large,
  1 is not; the texts from mace.builder.jobs (SAME_JOB, OTHER_JOB, LARGE_RUN, describe) and from
  mace.gui.builder_routes (NO_OUT, NO_WORK);
- the replay tolerance of the seeded kind from the fragment kinds (EMBED_TOL, BK107).
"""
import json
import math
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

GUI_DIR = Path(__file__).resolve().parent / "gui"
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

import guiharness as H  # noqa: E402
import p4util as U  # noqa: E402

from mace.builder.base import Built, BuilderKind  # noqa: E402

pytest.importorskip("ase")
pytestmark = pytest.mark.gui


def work_files(source, values, *, ctx, seed=None):
    """``test.workdir``: a temporary folder in ``ctx.work_dir`` with one file (packing.py's way with Packmol's
    files), the folder it used left as ``work_dir.txt`` there, then two H atoms."""
    import tempfile
    from mace.core.structure import Structure
    with tempfile.TemporaryDirectory(prefix=".mace-work-", dir=ctx.work_dir) as d:
        Path(d, "input.inp").write_text("work file\n")
    Path(ctx.work_dir, "work_dir.txt").write_text(str(Path(ctx.work_dir).resolve()))
    return Built(structure=Structure.from_cell([1, 1], [(0.0, 0.0, 0.0), (0.74, 0.0, 0.0)], [None, None, None],
                                               pbc=(False, False, False)), summary="H2")


KINDS = (BuilderKind(id="test.workdir", title="Fake work folder kind", group="cell",
                     fn="test_bld_enumerate_route:work_files", accepts=(), produces=(0,), pool=True, hidden=True),)

KIND = "enumerate.groups"
BENZENE = "benzene.xyz"
SITES = [7, 8, 9, 10, 11, 12]                   # the GUI's atom numbers start at 1
LABELS = ["F7", "F7-F8", "F7-F9", "F7-F10"]
LARGE_COUNT = 3


def _benzene_xyz():
    lines = []
    for el, r in (("C", 1.39), ("H", 1.39 + 1.09)):
        for i in range(6):
            a = math.radians(60 * i)
            lines.append(f"{el} {r * math.cos(a):.6f} {r * math.sin(a):.6f} 0.000000")
    return "12\nbenzene, a regular hexagon\n" + "\n".join(lines) + "\n"


def _needs_rdkit():
    r = subprocess.run([sys.executable, "-c", "import rdkit"], capture_output=True)
    if r.returncode:
        pytest.skip("needs RDKit (enumerate.groups places its groups with RDKit)")


def _write(root, name, structure, vacuum=True):
    """A Structure as the extxyz the GUI reads back with its periodicity (open axes boxed)."""
    from ase.io import write
    from mace.builder.base import GUI_BOX_VACUUM_A
    atoms = structure.to_ase(vacuum=GUI_BOX_VACUUM_A)
    atoms.pbc = list(structure.pbc)
    write(str(root / name), atoms, format="extxyz")
    return name


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    _needs_rdkit()
    tmp = tmp_path_factory.mktemp("bldenum")
    root = H.examples_copy(tmp)
    (root / BENZENE).write_text(_benzene_xyz())
    extra = dict(MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2", XDG_DATA_HOME=str(tmp / "xdgdata"),
                 MACE_CONFIG_DIR=str(tmp / "cfg"), MACE_SITE_CONFIG=str(tmp / "site.toml"),
                 MACE_BUILDER_LARGE_COUNT=str(LARGE_COUNT))
    proc, base, _ = H.start_server(root, tmp / "xdg", **extra)
    yield {"base": base, "root": root, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


def _post(base, route, body):
    return U.post(base, "api/" + route, body)


def _done(base, st, r, timeout=300):
    """A route's answer: at once (200), or its task's result (202); a refused or failed task as
    ``{"_failed": status, ...its answer}``."""
    if st == 200:
        return r
    if st == 400:                                       # refused before the task wrote anything
        return {"_failed": st, **r}
    assert st == 202, (st, r)
    tid = r["task"]["id"]

    def look():
        st2, _, r2 = U.req(base, f"api/tasks/{tid}/result")
        if st2 == 409 and ((r2 or {}).get("task") or {}).get("state") in ("queued", "running"):
            return None                                 # still running (a failed task answers 409 too)
        return r2 if st2 == 200 else {"_failed": st2, **(r2 if isinstance(r2, dict) else {})}
    out = H._poll(look, timeout)
    assert out, tid
    return out


def _params(sites=SITES, groups="F", most=2, **kw):
    return {"groups.sites": sites, "groups.set": groups, "groups.max_per_cell": most, **kw}


def _estimate(base, source, params):
    st, _, r = _post(base, f"builder/run/{KIND}", {"source": {"path": source}, "params": params, "preview": True,
                                                    "wait": 0})
    return _done(base, st, r)


def _job(base, source, params, out, **kw):
    """The job route as the panel sends it: a refusal found before the job writes answers 400 within ``wait``."""
    st, _, r = _post(base, f"builder/run/{KIND}", {"source": {"path": source}, "params": params, "out": out,
                                                    "wait": 20, **kw})
    return _done(base, st, r)


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _unpack(preview):
    from mace.gui import cache
    cell, frac, numbers = cache.unpack_arrays(preview)
    return cell, frac, [int(z) for z in numbers]


def _centered(points):
    c = [sum(p[k] for p in points) / len(points) for k in range(3)]
    return [[p[k] - c[k] for k in range(3)] for p in points]


def test_a_preview_is_the_estimate_with_the_first_candidates_and_writes_nothing(served):
    from mace.builder import jobs
    base, root = served["base"], served["root"]
    before = _tree(root)
    r = _estimate(base, BENZENE, _params())
    assert "_failed" not in r, r
    assert (r["count"], r["count_is_bound"]) == (4, False), r
    assert [c["label"] for c in r["candidates"]] == LABELS
    assert [c["formula"] for c in r["candidates"]] == ["C6H5F", "C6H4F2", "C6H4F2", "C6H4F2"]
    assert all(c["n"] == 12 for c in r["candidates"])          # each F replaces one H
    assert isinstance(r["seed"], int)
    assert r["estimate"].startswith("4 candidates, about ") and " on disk, " in r["estimate"], r["estimate"]
    # the first candidate is the pane's preview, with the readout the pane shows
    assert r["n"] == 12 and r["readout"]["formula"] == "C6H5F" and r["readout"]["notes"] == ["F7"]
    assert _unpack(r["preview"])[2] == _unpack(r["candidates"][0]["preview"])[2]
    # BK64: 4 > MACE_BUILDER_LARGE_COUNT 3, and the CLI's question
    assert r["large"] is True and r["ask"] == jobs.LARGE_ASK.format(why=f"more than {LARGE_COUNT} candidates")
    assert _tree(root) == before                                # nothing written


def test_below_the_thresholds_the_estimate_asks_nothing(served):
    r = _estimate(served["base"], BENZENE, _params(most=1))
    assert (r["count"], r["large"], r["ask"]) == (1, False, None), r
    assert [c["label"] for c in r["candidates"]] == ["F7"]


def test_the_job_writes_the_preview_first_and_waits_for_confirm_above_the_thresholds(served):
    from mace.builder import jobs
    from mace.builder.kinds.fragments import EMBED_TOL
    base, root = served["base"], served["root"]
    r = _estimate(base, BENZENE, _params())
    params = _params(seed=r["seed"])
    refused = _job(base, BENZENE, params, "jobs/benz_f2")
    assert refused.get("_failed") == 400, refused
    (ref,) = refused["refusals"]
    # F456-218 (5.3 b: the time two runs measure): the sentence's time part is the job's own probe, read from the
    # job's refusal; the preview measured its own ("about 1 s" against "under 1 s" in one CI run). Every other
    # part of the sentence is the preview's: the count, the bound and the disk.
    m = re.fullmatch(re.escape(jobs.LARGE_RUN).replace(re.escape("{estimate}"), "(.+)"), ref["reason"])
    assert m, ref["reason"]
    when = m.group(1).rpartition(", ")[2]
    assert re.fullmatch(r"under 1 s|about \S.*", when), when
    head = r["estimate"].rpartition(", ")[0]
    assert ref["reason"] == jobs.LARGE_RUN.format(estimate=f"{head}, {when}") and ref["axis"] == "confirm_large"
    assert not (root / "jobs" / "benz_f2").exists()
    done = _job(base, BENZENE, params, "jobs/benz_f2", confirm=True)
    assert "_failed" not in done, done
    assert (done["count"], done["status"], done["out"]) == (4, "done", "jobs/benz_f2")
    lines = [json.loads(x) for x in (root / "jobs" / "benz_f2" / jobs.INDEX_FILE).read_text().splitlines()]
    assert [x["variant"]["label"] for x in lines] == LABELS
    # the job's first candidate is the preview's (exact replay class: within the kind's tolerance)
    from ase.io import read
    got = read(str(root / "jobs" / "benz_f2" / lines[0]["file"]))
    cell, frac, numbers = _unpack(r["candidates"][0]["preview"])
    import numpy as np
    seen = np.asarray(frac) @ np.asarray(cell).reshape(3, 3)
    assert [int(z) for z in got.numbers] == numbers
    d = np.abs(np.asarray(_centered(got.positions.tolist())) - np.asarray(_centered(seen.tolist())))
    assert float(d.max()) <= EMBED_TOL, float(d.max())
    # the listing of the job the server started (BK65)
    st, _, listing = U.req(base, f"api/builder/jobs/{done['job']}?offset=0&limit=100")
    assert st == 200 and listing["total"] == 4 and listing["job"]["status"] == "done", listing


def test_resume_this_job_and_refuse_another_in_its_folder(served):
    from mace.builder import jobs
    base, root = served["base"], served["root"]
    r = _estimate(base, BENZENE, _params(most=1))
    params = _params(most=1, seed=r["seed"])
    first = _job(base, BENZENE, params, "jobs/benz_f1")
    assert first["count"] == 1, first
    same = _job(base, BENZENE, params, "jobs/benz_f1")
    assert same.get("_failed") == 400, same
    (ref,) = same["refusals"]
    # the folder as it was given (never the server's absolute path), and Resume as the remedy
    assert (ref["reason"], ref["axis"], ref["fix"]) == (jobs.SAME_JOB.format(out="jobs/benz_f1"), "out", "resume")
    again = _job(base, BENZENE, params, "jobs/benz_f1", resume=True)
    assert "_failed" not in again and (again["count"], again["status"]) == (1, "done"), again
    other = _job(base, BENZENE, _params(most=2, seed=r["seed"]), "jobs/benz_f1", confirm=True)
    (ref,) = other["refusals"]
    assert (ref["reason"], ref["axis"], ref["fix"]) == (jobs.OTHER_JOB.format(out="jobs/benz_f1"), "out", "")


def test_a_job_needs_a_folder_inside_the_served_folder(served):
    from mace.gui import builder_routes as BR
    base = served["base"]
    title = "Enumerate functional groups"
    for out in (None, ""):
        body = {"source": {"path": BENZENE}, "params": _params(most=1)}
        if out is not None:
            body["out"] = out
        st, _, r = _post(base, f"builder/run/{KIND}", body)
        assert st == 400 and r["refusals"][0]["reason"] == BR.NO_OUT.format(kind=title), r
        assert r["refusals"][0]["axis"] == "out"
    st, _, r = _post(base, f"builder/run/{KIND}", {"source": {"path": BENZENE}, "params": _params(most=1),
                                                    "out": "../x"})
    assert st == 400 and r["refusals"][0]["axis"] == "out" and "outside" in r["refusals"][0]["reason"], r


def test_a_saved_candidate_carries_its_candidate_record(served):
    from mace.builder import jobs
    from mace.database.materials import MaterialDatabase
    base, root = served["base"], served["root"]
    out = root / "jobs" / "benz_f2"
    if not (out / jobs.JOB_FILE).is_file():
        r = _estimate(base, BENZENE, _params())
        _job(base, BENZENE, _params(seed=r["seed"]), "jobs/benz_f2", confirm=True)
    line = [json.loads(x) for x in (out / jobs.INDEX_FILE).read_text().splitlines()][2]
    (root / "saved").mkdir(exist_ok=True)
    st, _, r = _post(base, "builder/save", {"source": {"path": f"jobs/benz_f2/{line['file']}"}, "db": "materials.db",
                                            "folder": "saved"})
    assert st == 200, r
    rec = MaterialDatabase(str(root / "materials.db"), ase_db_path=str(root / "structures.db")).get_build_record(
        r["material_id"])
    assert rec.to_dict() == jobs.candidate_record_at(out, line["i"]).to_dict()


@pytest.mark.parametrize("case", ["3d_hkust_primitive", "2d_graphane", "1d_polyacetylene"])
def test_the_estimate_on_3d_2d_1d(served, case):
    import test_bld_enumerate_groups as EG
    root = served["root"]
    make, most, n = {"3d_hkust_primitive": (lambda: _hkust(EG), 1, 1), "2d_graphane": (EG.graphane, 1, 1),
                     "1d_polyacetylene": (lambda: EG.polyacetylene(1), 2, 2)}[case]
    s = make()
    name = _write(root, f"{case}.extxyz", s)
    hs = [i + 1 for i, z in enumerate(s.numbers) if z == 1]
    r = _estimate(served["base"], name, _params(sites=hs, most=most, **{"groups.clean": False}))
    assert "_failed" not in r, r
    assert (r["count"], r["count_is_bound"], len(r["candidates"])) == (n, False, n), r
    assert r["readout"]["dimensionality"].startswith(case[:2].upper())


def _hkust(EG):
    """HKUST-1's primitive cell, as test_bld_enumerate_groups' fixture makes it."""
    import spglib
    from ase import Atoms
    from mace.core.structure import Structure
    atoms, _ = EG.read_cif(EG.HKUST, (True, True, True))
    cell, frac, numbers = spglib.standardize_cell((atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers),
                                                  to_primitive=True)
    s = Structure.from_ase(Atoms(numbers=numbers, cell=cell, scaled_positions=frac, pbc=True), pbc=(True,) * 3)
    assert s.n_sites == 156 and s.numbers.count(1) == 24
    return s


# ---------------------------------------------------------------- a pool build's work folder (ctx.work_dir)

def _start_in(cwd, root, xdg, **extra):
    """`mace gui` started in `cwd` (start_server starts it in this process's folder)."""
    proc = H.ServerProcess([sys.executable, str(H.MACE_CLI), "--no-banner", "gui", "--dir", str(root), "--port", "0",
                            "--token", H.TOKEN], cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, env=H.env(xdg, **extra), start_new_session=True,
                           preexec_fn=H.die_with_pytest)
    lines = []
    for _ in range(40):
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        m = re.search(H.URL_RE, line)
        if m:
            return proc, m.group(1)
    proc.kill()
    raise AssertionError("server did not print its URL:\n" + "".join(lines))


def _read_only_cwd_server(tmp_path, **extra):
    root, ro = tmp_path / "served", tmp_path / "cwd"
    root.mkdir()
    ro.mkdir()
    proc, base = _start_in(ro, root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="1",
                           XDG_DATA_HOME=str(tmp_path / "xdgdata"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                           MACE_SITE_CONFIG=str(tmp_path / "site.toml"), **extra)
    ro.chmod(stat.S_IRUSR | stat.S_IXUSR)                   # the server's current folder: read-only from here
    return proc, base, root, ro


def _stop(proc, ro):
    ro.chmod(stat.S_IRWXU)
    proc.terminate()
    proc.wait(timeout=15)


def test_a_pool_build_keeps_its_work_files_in_its_work_folder(tmp_path):
    from mace.gui import builder_routes as BR
    if os.geteuid() == 0:
        pytest.skip("a read-only folder is writable for root")
    proc, base, root, ro = _read_only_cwd_server(tmp_path, MACE_GUI_TEST_HOOKS="1",
                                                 PYTHONPATH=str(Path(__file__).parent),
                                                 MACE_GUI_TEST_BUILDER_KINDS="test_bld_enumerate_route")
    try:
        st, _, r = _post(base, "builder/run/test.workdir", {"params": {}, "out": "work", "wait": 0})
        r = _done(base, st, r)
        assert "_failed" not in r and r["session"]["numbers"] == [1, 1], r
        assert (root / "work" / "work_dir.txt").read_text() == str((root / "work").resolve())
        assert [p.name for p in (root / "work").iterdir()] == ["work_dir.txt"]   # its temporary folder is gone
        assert not list(ro.iterdir())
        # an empty one is the server's refusal on the folder's own axis, before anything runs
        st, _, r = _post(base, "builder/run/test.workdir", {"params": {}, "out": ""})
        assert st == 400 and (r["refusals"][0]["axis"], r["refusals"][0]["reason"]) == (
            "out", BR.NO_WORK.format(kind="Fake work folder kind")), r
    finally:
        _stop(proc, ro)


def test_box_of_molecules_works_in_its_work_folder_never_the_server_folder(tmp_path):
    from mace.builder import deps
    if not deps.status("packmol")[0]:
        pytest.skip("needs packmol")
    _needs_rdkit()
    if os.geteuid() == 0:
        pytest.skip("a read-only folder is writable for root")
    proc, base, root, ro = _read_only_cwd_server(tmp_path)
    try:
        params = {"box.guest": "O", "box.count": 5, "box.size": [12.0, 12.0, 12.0], "seed": 3}
        st, _, r = _post(base, "builder/run/pack.box", {"params": params, "out": "work", "wait": 0})
        r = _done(base, st, r)
        assert "_failed" not in r, r
        assert r["session"]["numbers"].count(8) == 5, r.get("session", {}).get("numbers")
        assert (root / "work").is_dir() and not list((root / "work").glob(".mace-pack-*"))
        assert not list(ro.iterdir())
    finally:
        _stop(proc, ro)
