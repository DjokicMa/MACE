"""The parent record of a CRYSTAL follow-up deck on the routes that write it in a private folder, copy it or rename
it: the record (``<deck stem>.handoff/handoff.json``) goes where its deck goes, naming the same parent run from the
deck's new folder.

GUI routes run through the real ``mace gui`` server's API (no browser): Write decks now and Batch Setup run the CLI in
a private folder inside the output folder and move what it wrote; ``commands.sh`` replays Batch at the command line.
Inputs: the example suite's hBN OPT; a second output of the same name in a sibling folder is the OPT's restart from
its final geometry. CLI routes run ``mace_cli`` as a subprocess with HOME and the XDG folders inside the test's own
folder.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))

import submit_util as SU  # noqa: E402
import test_uxr2_LIN_restart_lineage as L  # noqa: E402
import test_uxr2_LINB_record as R  # noqa: E402

pytest.importorskip("ase")          # opt2d12 reads the parent's structure with ase

RECORD = "handoff.json"


def _tree(d: Path) -> dict:
    """{path from ``d``: sha256} of every file under ``d`` (the names record of S-64 is not a deck's file)."""
    return {p.relative_to(d).as_posix(): R._sha(p) for p in sorted(Path(d).rglob("*"))
            if p.is_file() and p.name not in (".mace_names.json", ".mace_names.json.lock")}


def _hbn(cli_root: Path):
    """The suite's hBN OPT deck and output, and the output of its restart a day later from the final geometry."""
    R.cli(cli_root, "examples", "copy", "suite")
    src = cli_root / "suite" / L.HBN / "OPT"
    deck, out = (src / "hBN_opt.d12").read_text(), (src / "hBN_opt.out").read_text()
    return deck, out, L._later(L._from_final(out), 23)


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("linb_routes")
    s = SU.Served(tmp, MACE_SITE_CONFIG="none")
    try:
        deck, out, later = _hbn(tmp / "cli")
        L._run(s.root / "one", "hBN_opt", deck, out, f9=R.OPT9)
        L._run(s.root / "dup" / "A", "hBN_opt", deck, out, f9=R.OPT9)
        L._run(s.root / "dup" / "B", "hBN_opt", deck, later, f9=R.OPT9)
        L._run(s.root / "wd", "hBN_opt", deck, out, f9=R.OPT9)
        yield s
    finally:
        s.stop()


def _plan(s, folder, files, calc, template=None):
    st, r = s.task_result(s.req("api/batch/plan", {"folder": folder, "files": files, "calc": calc,
                                                    "template_answers": template or {}, "overrides": {},
                                                    "wait": 1}), timeout=900)
    assert st == 200, r
    return r


def _write(s, bid, name):
    return s.task_result(s.req("api/batch/write", {"batch_id": bid, "wait": 1, "overwrite": False, "name": name}),
                         timeout=900)


def _replay(s, out, tmp_path):
    """``bash commands.sh`` in a fresh twin of the folder holding the batch (its decks/ empty), ``mace`` on the PATH
    being this tree's ``mace_cli``: the twin's batch folder."""
    B = s.root / out["folder_rel"]
    twin = tmp_path / "twin"
    shutil.copytree(B.parent, twin, ignore=shutil.ignore_patterns("decks"))
    (twin / B.name / "decks").mkdir()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "mace").write_text(f"#!/bin/bash\nexec {sys.executable} {SU.MACE_CLI} --no-banner \"$@\"\n")
    (bindir / "mace").chmod(0o755)
    env = R._env(tmp_path)
    env["PATH"] = f"{bindir}:{env['PATH']}"
    r = subprocess.run(["bash", str(twin / B.name / "commands.sh")], cwd=twin, env=env, capture_output=True,
                       text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    return twin / B.name


def _records_follow(s, out, parents: dict) -> list:
    """Each deck Batch wrote has its parent's record under its own stem, naming that parent from decks/; nothing
    is left under the name the CLI first gave it. ``parents``: {deck name prefix: the parent output}."""
    decks = sorted(s.root / x for x in out["written"] if x.endswith(".d12"))
    assert len(decks) == len(parents), out["written"]
    for deck in decks:
        rec = deck.parent / (deck.stem + ".handoff") / RECORD
        assert rec.is_file(), sorted(p.name for p in deck.parent.iterdir())
        parent = next(v for k, v in parents.items() if deck.name.startswith(k))
        got = json.loads(rec.read_text(encoding="utf-8"))["parent"]
        assert got["path"] == Path(os.path.relpath(parent, deck.parent)).as_posix(), got
        assert got["sha256"] == R._sha(parent), got
    folders = sorted(p.name for p in decks[0].parent.iterdir() if p.is_dir())
    assert folders == sorted(d.stem + ".handoff" for d in decks), folders
    return decks


def test_batch_moves_the_record_of_a_follow_up_kept_under_its_name(srv, tmp_path):
    """T7: a Batch follow-up whose name is not changed: its record is moved out of the private folder the CLI wrote
    it in, naming the parent from decks/; commands.sh re-creates the same files."""
    r = _plan(srv, "one", ["one/hBN_opt.out"], "SP", {"maxcycle": 331})
    st, out = _write(srv, r["batch_id"], "batch_one")
    assert st == 200 and out["code"] == 0, out
    assert not [c for c in out["commands"] if c.startswith("mv ")], out["commands"]
    _records_follow(srv, out, {"hBN_opt_": srv.root / "one" / "hBN_opt.out"})
    B = srv.root / out["folder_rel"]
    assert not [p for p in (B / "decks").iterdir() if p.name.startswith(".mace-decks-")]
    assert _tree(B / "decks") == _tree(_replay(srv, out, tmp_path) / "decks")


def test_batch_moves_the_record_of_a_renamed_follow_up_under_its_new_name(srv, tmp_path):
    """T7: two parents of one name in two subfolders: each deck is written under its run name and its record moves
    with it (no record left under the CLI's first name); commands.sh moves the record folder beside the deck's mv."""
    r = _plan(srv, "dup", ["dup/A/hBN_opt.out", "dup/B/hBN_opt.out"], "SP", {"maxcycle": 332})
    assert {f["rel"]: f.get("runs_as") for f in r["files"]} == {"dup/A/hBN_opt.out": "hBN_opt_A",
                                                                "dup/B/hBN_opt.out": "hBN_opt_B"}, r["files"]
    st, out = _write(srv, r["batch_id"], "batch_dup")
    assert st == 200 and out["code"] == 0, out
    decks = _records_follow(srv, out, {"hBN_opt_A_": srv.root / "dup" / "A" / "hBN_opt.out",
                                       "hBN_opt_B_": srv.root / "dup" / "B" / "hBN_opt.out"})
    sh = (srv.root / out["commands_rel"]).read_text()
    for deck in decks:
        assert f"/{deck.stem}.handoff/{RECORD}" in sh, sh
    assert sh.count("\nrmdir ") == 2, sh
    B = srv.root / out["folder_rel"]
    assert _tree(B / "decks") == _tree(_replay(srv, out, tmp_path) / "decks")


def test_write_decks_now_moves_the_record_with_the_deck(srv, tmp_path):
    """T7: Write decks now runs the printed command in a private folder inside the output folder; the deck's record
    is moved with it and holds the bytes the printed command writes when it is typed in a copy of the folder."""
    d = srv.root / "wd"
    st, _, r = srv.req("api/setup/run", {"source": {"path": "wd/hBN_opt.out"}, "calc_type": "SP", "wait": 300})
    assert st == 200 and r.get("json_text"), r
    before = _tree(d)
    st, s = srv.task_result(srv.req("api/setup/save", {"source": {"path": "wd/hBN_opt.out"}, "calc_type": "SP",
                                                       "json_text": r["json_text"], "write_decks": True, "wait": 1}),
                            timeout=600)
    assert st == 200 and s["code"] == 0, s
    made = {k: v for k, v in _tree(d).items() if k not in before}
    decks = [k for k in made if k.endswith(".d12")]
    assert len(decks) == 1, sorted(made)
    stem = decks[0][:-len(".d12")]
    assert f"{stem}.handoff/{RECORD}" in made, sorted(made)
    assert R._record(d / decks[0])["parent"]["path"] == "hBN_opt.out"
    assert not [p for p in d.iterdir() if p.name.startswith(".mace-decks-")]
    twin = tmp_path / "twin"
    shutil.copytree(d, twin / "wd", ignore=lambda _d, names: [n for n in names if n in (decks[0], stem + ".handoff")])
    p = subprocess.run([sys.executable, str(R.MACE_CLI), "--no-banner", *s["argv"]], cwd=str(twin),
                       env=R._env(tmp_path), capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    typed = _tree(twin / "wd")
    assert {k: typed.get(k) for k in made if not k.endswith(".json") or k.endswith(RECORD)} == \
        {k: v for k, v in made.items() if not k.endswith(".json") or k.endswith(RECORD)}


def test_a_record_an_earlier_batch_wrote_is_still_read(tmp_path):
    """T7: an earlier Batch wrote ``{parent, geometry_source_calc_id}`` beside a renamed follow-up when a database
    recorded the parent; a database build still records that parent, not the restart the geometry alone points to."""
    w, deck, outs = R._chain(tmp_path)
    R._build(tmp_path, "w/opt", "w/materials.db")
    db = w / "materials.db"
    a = R._of_output(db, "hBN_opt.out")["calc_id"]
    renamed = deck.with_name("hBN_A_" + deck.name)
    deck.rename(renamed)
    shutil.rmtree(deck.parent / (deck.stem + ".handoff"))
    old = {"parent": {"path": "../opt/hBN_opt.out", "sha256": R._sha(w / "opt" / "hBN_opt.out"), "calc_id": a},
           "geometry_source_calc_id": a}
    (renamed.parent / (renamed.stem + ".handoff")).mkdir()
    (renamed.parent / (renamed.stem + ".handoff") / RECORD).write_text(json.dumps(old) + "\n", encoding="utf-8")
    renamed.with_suffix(".out").write_text(outs["FREQ"])
    R._build(tmp_path, "w", "w/materials.db")
    freq = R._of_output(db, renamed.with_suffix(".out").name)
    assert R._parent(db, freq) == ("hBN_opt.out", None), R._parent(db, freq)
    R._no_db_above(tmp_path)


def _names_parent(deck: Path, parent: Path) -> dict:
    """The record beside ``deck`` names ``parent`` (its path from the deck's folder, its sha256)."""
    rec = R._record(deck)
    assert (deck.parent / rec["parent"]["path"]).resolve() == parent.resolve(), rec
    assert rec["parent"]["path"] == Path(os.path.relpath(parent, deck.parent)).as_posix(), rec
    assert rec["parent"]["sha256"] == R._sha(parent), rec
    return rec


def test_a_progress_plan_stages_the_deck_s_record_with_it(tmp_path):
    """T19: `mace submit --progress` copies a deck into its step folder under the step's name; its record goes
    with it, naming the same parent from the step folder, and the deck's own record is left as it was."""
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / "fs")
    w, deck, outs = R._chain(tmp_path)
    calcs = tmp_path / "calcs"
    calcs.mkdir()
    R.cli(tmp_path, "opt2d12", "--out-file", w / "opt" / "hBN_opt.out", "--calc-type", "OPT", "--non-interactive",
          "--output-dir", calcs)
    (mine,) = calcs.glob("*.d12")
    own = R._record(mine)
    p = R.cli(tmp_path, "submit", "--progress", "opt_sp", ".", fake=fake, cwd=calcs)
    m = re.search(r"Workflow ID:\s*(workflow_\S+)", p.stdout + p.stderr)
    assert m, (p.stdout + p.stderr)[-3000:]
    db = calcs / f".mace_context_{m.group(1)}" / "materials.db"
    (opt,) = [r for r in R._rows(db) if r["calc_type"] == "OPT"]
    staged = Path(opt["input_file"])
    assert staged.parent != calcs and staged.read_bytes() == mine.read_bytes()
    _names_parent(staged, w / "opt" / "hBN_opt.out")
    assert R._record(mine) == own
    R._no_db_above(tmp_path)


def test_an_organized_copy_keeps_the_record_and_a_rebuild_follows_it(tmp_path):
    """T20: `mace manager --organize` copies a deck into its calculation folder as <material>_<type>; its record goes
    with it. Built again from the folders (the copy's output beside it), the FREQ's parent is the OPT its deck was
    written from, recorded, not the restart the geometry alone points to."""
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / "fs")
    w, deck, outs = R._chain(tmp_path)
    R.cli(tmp_path, "manager", "--d12-dir", ".", "--organize", "--max-jobs", "5", "--reserve", "0", fake=fake,
          cwd=w / "freq")
    rows = R._rows(w / "freq" / "materials.db")
    assert len(rows) == 1, rows
    copy = Path(rows[0]["input_file"])
    assert copy.parent != deck.parent and copy.read_bytes() == deck.read_bytes()
    _names_parent(copy, w / "opt" / "hBN_opt.out")
    copy.with_suffix(".out").write_text(outs["FREQ"])
    R._build(tmp_path, "w", "w/again.db")
    freq = R._of_output(w / "again.db", copy.with_suffix(".out").name)
    assert R._parent(w / "again.db", freq) == ("hBN_opt.out", None), R._parent(w / "again.db", freq)
    R._no_db_above(tmp_path)


def test_defects_potc_decks_record_the_job_they_read(tmp_path):
    """T21: each POTC deck `mace defects potc` stages names its defect job's output (its prerequisite: the run
    whose wavefunction it reads); a job with no output yet gets no record."""
    from _defects_fixtures import mgo_host
    (tmp_path / "mgo.d12").write_text(mgo_host())
    R.cli(tmp_path, "defects", "build", "mgo.d12", "--vacancy", "O", "--site-label", "1", "--supercon", "2x2x2",
          "--charges", "0,2", "-o", "set")
    d = tmp_path / "set"
    for job in ("mgo_pris", "mgo_q0", "mgo_qp2"):
        (d / f"{job}.f9").write_bytes(b"F9" + job.encode())
    for job in ("mgo_pris", "mgo_q0"):
        (d / f"{job}.out").write_text(f"{job} output\n")
    R.cli(tmp_path, "defects", "potc", "set")
    for job in ("mgo_pris", "mgo_q0"):
        rec = _names_parent(d / "potc" / f"{job}_potc.d3", d / f"{job}.out")
        assert rec["parent"]["path"] == f"../{job}.out"
    assert (d / "potc" / "mgo_qp2_potc.d3").is_file() and not (d / "potc" / "mgo_qp2_potc.handoff").exists()
    assert not list(d.glob("*.handoff"))
    R._no_db_above(tmp_path)
