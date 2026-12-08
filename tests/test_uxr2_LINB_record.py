"""The parent record of a CRYSTAL deck written from a finished run, ``<deck stem>.handoff/handoff.json``, and the one
reader of every parent record: a database records the parent a record names instead of inferring it, on every route
that stores the deck's row, also for a run that never completes.

Inputs: the example suite's hBN slab. A is its OPT; A' is A's restart (GUESSP, A's ``.f9`` staged as
``<deck stem>.f20``, its output the OPT's output from A's final geometry on, a day later: the same final
geometry); the FREQ deck is written from A by the real ``mace opt2d12`` into a sibling folder. Inferred from the
geometry alone, the FREQ's parent is the newest OPT at its starting geometry, A'; its record names A. Every case
runs ``mace_cli`` (and the job's own callback, ``manager.py``) as a subprocess with HOME and the XDG folders
inside its own folder, and SLURM stubbed out (``fake_slurm``).
"""
import json
import os
import re
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_uxr2_LIN_restart_lineage as L  # noqa: E402
from fake_slurm import FakeSlurm  # noqa: E402
from helpers import REPO_ROOT, mace_env  # noqa: E402

MACE_CLI = REPO_ROOT / "mace_cli"
MANAGER = REPO_ROOT / "mace" / "queue" / "manager.py"
TIMEOUT = 900
OPT9 = b"OPT density matrix\n" * 4096
RESTART = "hBN_opt_opt_PBE-D3_optimized"
#: the line CRYSTAL's MPI launcher prints for a rank the kernel killed (the corpus's
#: FAILED_QA/3_dia3_opt_killed_signal9_oom.out; crystal_errors' "oom" class)
KILLED = "KILLED BY SIGNAL: 9 (Killed)"


def _env(root: Path, fake: FakeSlurm = None) -> dict:
    extra = {k: v for k, v in fake.env.items() if k == "PATH" or k.startswith("FAKE")} if fake else {}
    env = mace_env(root, USER="tester", MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none",
                   XDG_DATA_HOME=str(root / "xdg-data"), **extra)
    for k in ("COLORTERM", "TERM", "MACE_RECOVER_MAX_AGE_DAYS", "MACE_DB_PATH", "MACE_CONTEXT_DIR",
              "MACE_WORKFLOW_ID", "MACE_ISOLATION_MODE"):
        env.pop(k, None)
    return env


def cli(root: Path, *args, fake: FakeSlurm = None, cwd: Path = None) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd or root),
                       env=_env(root, fake), capture_output=True, text=True, timeout=TIMEOUT,
                       stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def callback(root: Path, fake: FakeSlurm, cwd: Path, db: Path) -> subprocess.CompletedProcess:
    """The job's completion callback, as its job script's last line runs it."""
    env = dict(_env(root, fake), PYTHONPATH=str(REPO_ROOT), MACE_HOME=str(REPO_ROOT))
    p = subprocess.run([sys.executable, str(MANAGER), "--callback-mode", "completion", "--db-path", str(db)],
                       cwd=str(cwd), env=env, capture_output=True, text=True, timeout=TIMEOUT,
                       stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def _no_db_above(root: Path) -> None:
    """No case writes a materials.db outside its own folder (HOME is inside it)."""
    assert not [p for p in Path(root).parents if (p / "materials.db").exists()]
    assert not list((Path(root) / "home").rglob("materials.db"))


def _chain(root: Path):
    """A and A' in sibling folders of ``w``, and the FREQ deck ``mace opt2d12`` writes from A into ``w/freq``."""
    cli(root, "examples", "copy", "suite")
    src = root / "suite" / L.HBN
    decks = {k: (src / k / f"hBN_{k.lower()}.d12").read_text() for k in ("OPT", "FREQ")}
    outs = {k: (src / k / f"hBN_{k.lower()}.out").read_text() for k in ("OPT", "FREQ")}
    w = root / "w"
    L._run(w / "opt", "hBN_opt", decks["OPT"], outs["OPT"], f9=OPT9)
    L._run(w / "optg", RESTART, L._with_guessp(decks["OPT"]), L._later(L._from_final(outs["OPT"]), 23),
           f20=w / "opt" / "hBN_opt.f9")
    (w / "freq").mkdir()
    cli(root, "opt2d12", "--out-file", w / "opt" / "hBN_opt.out", "--calc-type", "FREQ", "--non-interactive",
        "--output-dir", w / "freq")
    decks = sorted((w / "freq").glob("*.d12"))
    assert len(decks) == 1, sorted(p.name for p in (w / "freq").iterdir())
    return w, decks[0], outs


def _killed(text: str) -> str:
    """The FREQ output of a run killed half way: its first half, then the launcher's line."""
    cut = text.rindex("\n", 0, len(text) // 2) + 1
    assert " EEEEEEEEEE TERMINATION" not in text[:cut]
    return text[:cut] + f"\n===================================================================================\n" \
                        f"=   {KILLED}\n"


def _rows(db: Path) -> list:
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM calculations ORDER BY rowid")]


def _named(db: Path) -> dict:
    """{calc id: the file name of its output, else of its input}."""
    return {r["calc_id"]: Path(r["output_file"] or r["input_file"] or "").name for r in _rows(db)}


def _of_output(db: Path, name: str) -> dict:
    got = [r for r in _rows(db) if Path(r["output_file"] or "").name == name]
    assert len(got) == 1, (name, _named(db))
    return got[0]


def _of_input(db: Path, deck: Path) -> list:
    return [r for r in _rows(db) if Path(r["input_file"] or "").name == deck.name]


def _parent(db: Path, row: dict) -> tuple:
    """(the file name of the row's geometry source, its lineage flag)."""
    flag = json.loads(row["flags_json"] or "{}").get("lineage")
    return _named(db).get(row["geometry_source_calc_id"]), flag


def _tree_parent(tree: str, calc_id: str, ids) -> str:
    """The calc id (of ``ids``) on the line ``calc_id``'s line is drawn under in ``mace database --tree``."""
    lines = tree.splitlines()

    def depth(line):
        m = re.search(r"[A-Za-z]", line)
        return m.start() if m else -1
    for i, line in enumerate(lines):
        if calc_id in line:
            for above in reversed(lines[:i]):
                if 0 <= depth(above) < depth(line):
                    return next((c for c in ids if c in above), above)
            return None
    raise AssertionError(f"{calc_id} not in the tree:\n{tree}")


def _build(root: Path, folder: str, db: str) -> None:
    cli(root, "analyze", "--extract-properties", folder, "--db-path", db, "--register", "--skip-unchanged")


# --- T9 -------------------------------------------------------------------------------------------------------

def test_a_freq_written_from_an_opt_shows_under_that_opt_not_under_its_restart(tmp_path):
    w, deck, outs = _chain(tmp_path)
    deck.with_suffix(".out").write_text(L._later(outs["FREQ"], 25))
    _build(tmp_path, "w", "w/materials.db")
    db = w / "materials.db"
    freq, a = _of_output(db, deck.with_suffix(".out").name), _of_output(db, "hBN_opt.out")
    # inferred from its geometry the FREQ is A''s (the newest OPT it starts from); its record names A
    assert _parent(db, freq) == ("hBN_opt.out", None), _parent(db, freq)
    assert _parent(db, _of_output(db, RESTART + ".out")) == ("hBN_opt.out", "inferred")
    assert freq["material_id"] == a["material_id"] == "hBN"
    tree = cli(tmp_path, "database", "--action", "calculations", "--material-id", "hBN", "--tree",
               "--db-path", db).stdout
    assert _tree_parent(tree, freq["calc_id"], _named(db)) == a["calc_id"], tree
    record = json.loads((w / "freq" / (deck.stem + ".handoff") / "handoff.json").read_text())
    assert record["parent"]["path"] == "../opt/hBN_opt.out" and record["handoff"] == {} and record["flags"] == {}
    _no_db_above(tmp_path)


# --- T10a-d: a follow-up that never completes shows its parent -------------------------------------------------

def test_a_killed_freq_built_from_its_folder_shows_its_parent(tmp_path):
    w, deck, outs = _chain(tmp_path)
    deck.with_suffix(".out").write_text(_killed(outs["FREQ"]))
    _build(tmp_path, "w", "w/materials.db")
    db = w / "materials.db"
    (row,) = _of_input(db, deck)
    assert row["status"] == "failed", row
    assert _parent(db, row) == ("hBN_opt.out", None), (_parent(db, row), row["material_id"])
    _no_db_above(tmp_path)


def test_a_finished_deck_of_a_progress_plan_keeps_its_parent_record(tmp_path):
    fake = FakeSlurm(tmp_path / "fs")
    w, deck, outs = _chain(tmp_path)
    deck.with_suffix(".out").write_text(L._later(outs["FREQ"], 25))
    p = cli(tmp_path, "submit", "--progress", "opt_sp_freq", deck.relative_to(w), fake=fake, cwd=w)
    assert "Finished already, not run again" in p.stdout, p.stdout[-3000:]
    (db,) = w.glob("freq/.mace_context_*/materials.db") or w.glob(".mace_context_*/materials.db")
    (row,) = _of_input(db, deck)
    assert row["status"] == "completed", row
    parent = json.loads(row["settings_json"] or "{}").get("parent")
    # the workflow's own database holds no row of A: the record's parent is kept, no edge is made up
    assert parent and parent["path"] == "../opt/hBN_opt.out", row["settings_json"]
    assert row["geometry_source_calc_id"] is None
    _no_db_above(tmp_path)


def _submitted_freq(tmp_path):
    """A and A' built into ``w/materials.db``, the FREQ deck submitted there by ``mace submit`` (recorded)."""
    fake = FakeSlurm(tmp_path / "fs")
    w, deck, outs = _chain(tmp_path)
    for sub in ("opt", "optg"):
        _build(tmp_path, f"w/{sub}", "w/materials.db")
    cli(tmp_path, "submit", deck.relative_to(w), fake=fake, cwd=w)
    db = w / "materials.db"
    (row,) = _of_input(db, deck)
    assert row["status"] == "submitted" and row["slurm_job_id"], row
    return fake, w, deck, outs, db, row


def _ends(tmp_path, fake, deck, db, row, text, state):
    """The job of ``row`` leaves the queue with ``text`` as its output; its callback records it."""
    deck.with_suffix(".out").write_text(text)
    job = row["slurm_job_id"]
    fake.remove_record(job)
    fake.update(sacct={job: [[job, state, datetime.now().strftime("%Y-%m-%dT%H:%M:%S")]]})   # ended now
    callback(tmp_path, fake, deck.parent, db)


def _recovered(tmp_path, *how):
    """The submitted FREQ killed (out of memory), then `mace recover` (``how``: ``--yes`` resubmits it, its new row
    submitted; ``--prepare-only`` writes the fixed job script and a pending recovery row): that row."""
    fake, w, deck, outs, db, row = _submitted_freq(tmp_path)
    _ends(tmp_path, fake, deck, db, row, _killed(outs["FREQ"]), "OUT_OF_MEMORY")
    first = next(r for r in _rows(db) if r["calc_id"] == row["calc_id"])
    assert first["status"] == "failed" and first["error_type"] == "memory_error", first
    said = cli(tmp_path, "recover", "--db", db, *how, fake=fake, cwd=w)
    new = [r for r in _of_input(db, deck) if r["calc_id"] != row["calc_id"]]
    assert len(new) == 1, said.stdout[-3000:] + said.stderr[-2000:]
    return fake, w, deck, outs, db, new[0]


def test_a_resubmitted_freq_completed_through_the_callback_shows_its_parent(tmp_path):
    fake, w, deck, outs, db, new = _recovered(tmp_path, "--yes")
    assert new["status"] == "submitted", new
    _ends(tmp_path, fake, deck, db, new, L._later(outs["FREQ"], 26), "COMPLETED")
    done = next(r for r in _rows(db) if r["calc_id"] == new["calc_id"])
    assert done["status"] == "completed", done
    assert _parent(db, done) == ("hBN_opt.out", None), (_parent(db, done), done["material_id"])
    _no_db_above(tmp_path)


def test_a_recovery_attempt_killed_again_keeps_its_parent(tmp_path):
    fake, w, deck, outs, db, new = _recovered(tmp_path, "--action", "recover", "--prepare-only")
    assert new["status"] == "pending" and json.loads(new["settings_json"])["is_recovery_attempt"], new
    assert _parent(db, new) == ("hBN_opt.out", None), (_parent(db, new), new["material_id"])
    # its printed command submitted it; the job is killed again
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET status = 'submitted', slurm_job_id = '7777' WHERE calc_id = ?",
                     (new["calc_id"],))
    _ends(tmp_path, fake, deck, db, dict(new, slurm_job_id="7777"), _killed(outs["FREQ"]), "OUT_OF_MEMORY")
    again = next(r for r in _rows(db) if r["calc_id"] == new["calc_id"])
    assert again["status"] == "failed", again
    assert _parent(db, again) == ("hBN_opt.out", None), _parent(db, again)
    _no_db_above(tmp_path)


# --- the record and the CLI routes that write it (T1-T4) ------------------------------------------------------------

def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _record(deck: Path) -> dict:
    return json.loads((deck.parent / (deck.stem + ".handoff") / "handoff.json").read_text(encoding="utf-8"))


def test_opt2d12_writes_the_record_beside_the_deck_and_none_for_a_deck_alone(tmp_path):
    """T1: one line of canonical JSON, LF; the parent's path from the deck's folder, its sha256 and the calc id the
    database beside it records (a hint); a deck given with --d12-file alone gets none."""
    w, deck, outs = _chain(tmp_path)
    text = (w / "freq" / (deck.stem + ".handoff") / "handoff.json").read_bytes().decode("utf-8")
    sha = _sha(w / "opt" / "hBN_opt.out")
    assert text == ('{"flags":{},"geometry_source_calc_id":null,"handoff":{},"parent":{"calc_id":null,'
                    f'"path":"../opt/hBN_opt.out","sha256":"{sha}"}}}}\n'), text
    _build(tmp_path, "w/opt", "w/materials.db")
    a = _of_output(w / "materials.db", "hBN_opt.out")["calc_id"]
    (w / "freq2").mkdir()
    cli(tmp_path, "opt2d12", "--out-file", w / "opt" / "hBN_opt.out", "--calc-type", "FREQ", "--non-interactive",
        "--output-dir", w / "freq2")
    (deck2,) = (w / "freq2").glob("*.d12")
    assert _record(deck2)["parent"]["calc_id"] == _record(deck2)["geometry_source_calc_id"] == a
    (w / "alone").mkdir()
    cli(tmp_path, "opt2d12", "--d12-file", w / "opt" / "hBN_opt.d12", "--calc-type", "SP", "--non-interactive",
        "--output-dir", w / "alone")
    assert list((w / "alone").glob("*.d12")) and not list((w / "alone").glob("*.handoff")), \
        sorted(p.name for p in (w / "alone").iterdir())
    _no_db_above(tmp_path)


def _sp_pair(root: Path):
    """The suite's hBN SP in ``w/sp`` (its ``.f9`` a stand-in) and the same SP a day later in ``w/sp2``."""
    cli(root, "examples", "copy", "suite")
    src = root / "suite" / L.HBN
    deck, out = (src / "SP" / "hBN_sp.d12").read_text(), (src / "SP" / "hBN_sp.out").read_text()
    w = root / "w"
    L._run(w / "sp", "hBN_sp", deck, out, f9=b"SP density matrix\n" * 64)
    L._run(w / "sp2", "hBN_sp2", deck, L._later(out, 24), f9=b"SP density matrix\n" * 64)
    return w, src


def test_a_band_written_by_opt2d3_takes_its_scf_as_its_prerequisite(tmp_path):
    """T2: inferred, a properties run's prerequisite is the newest SP at its geometry (here hBN_sp2, a day later);
    its record names the SP it was written from."""
    w, src = _sp_pair(tmp_path)
    cli(tmp_path, "opt2d3", "-i", w / "sp" / "hBN_sp.out", "-t", "BAND", "--non-interactive", "--output-dir",
        w / "band")
    decks = sorted((w / "band").glob("*.d3"))
    assert len(decks) == 1, sorted(p.name for p in (w / "band").iterdir())
    deck = decks[0]
    assert _record(deck)["parent"]["path"] == "../sp/hBN_sp.out"
    deck.with_suffix(".out").write_text((src / "BAND" / "hBN_band.out").read_text())
    _build(tmp_path, "w", "w/materials.db")
    db = w / "materials.db"
    band = _of_output(db, deck.with_suffix(".out").name)
    flag = json.loads(band["flags_json"] or "{}").get("lineage")
    assert (_named(db).get(band["prerequisite_calc_id"]), flag) == ("hBN_sp.out", None), \
        (_named(db).get(band["prerequisite_calc_id"]), flag)
    assert band["geometry_source_calc_id"] is None
    _no_db_above(tmp_path)


def test_mace_next_hands_a_crystal_run_to_opt2d12_which_writes_the_record(tmp_path):
    """T3: `mace next <CRYSTAL run> --code crystal` writes through opt2d12, so its deck has the record."""
    w, deck, outs = _chain(tmp_path)
    cli(tmp_path, "next", "--batch", "--code", "crystal", "--calc-type", "SP", "--output-dir", w / "n3",
        w / "opt" / "hBN_opt.out")
    (sp,) = (w / "n3").glob("*.d12")
    assert _record(sp)["parent"] == {"path": "../opt/hBN_opt.out", "sha256": _sha(w / "opt" / "hBN_opt.out"),
                                     "calc_id": None}


def _qe_parent(folder: Path) -> Path:
    """A finished QE OPT of diamond with its run record and its input (``route_parity``)."""
    import shutil
    import pytest
    import route_parity
    pytest.importorskip("ase", reason="the QE writer needs ASE")
    out = route_parity.parent_run("qe", "default", "OPT", 3, folder).out
    (pwi,) = (folder / "parent-writer").glob("*.pwi")
    shutil.copyfile(pwi, out.with_suffix(".pwi"))
    shutil.rmtree(folder / "parent-writer")
    return out


def _code_env(root: Path, fake: FakeSlurm = None) -> dict:
    from test_cli_code_qe import child_env
    env = child_env(root)
    if fake is not None:
        env.update({k: v for k, v in fake.env.items() if k == "PATH" or k.startswith("FAKE")})
    return env


def _mace(env, *args, cwd) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd), env=env,
                       capture_output=True, text=True, timeout=TIMEOUT, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def test_the_cross_code_record_keeps_its_bytes(tmp_path):
    """T4: `mace next --code crystal` of a QE run writes the record it wrote before: one line of canonical JSON
    with the four keys, the parent's path from the deck's folder and its sha256."""
    from mace.core.identity import canonical_json
    out = _qe_parent(tmp_path / "proj" / "qe")
    env = _code_env(tmp_path)
    _mace(env, "next", "--batch", "--code", "crystal", "--calc-type", "SP", "--output-dir", tmp_path / "proj" / "cry",
          out, cwd=tmp_path / "proj")
    (deck,) = (tmp_path / "proj" / "cry").glob("*.d12")
    text = (deck.parent / (deck.stem + ".handoff") / "handoff.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert text == canonical_json(data) + "\n" and text.count("\n") == 1
    assert set(data) == {"parent", "geometry_source_calc_id", "handoff", "flags"} and data["handoff"]
    assert data["parent"] == {"path": f"../qe/{out.name}", "sha256": _sha(out), "calc_id": None}
    assert data["geometry_source_calc_id"] is None


# --- another code's child: its sidecar read by the same reader (T5, T5b) ---------------------------------------------

def _diamond_opt(folder: Path) -> Path:
    import lzma
    import shutil
    from test_cli_code_qe import DIAMOND_CIF
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "diamond_opt.out"
    out.write_bytes(lzma.decompress((DIAMOND_CIF.parent / "diamond_opt.out.xz").read_bytes()))
    shutil.copyfile(DIAMOND_CIF.parent / "diamond_opt.d12", folder / "diamond_opt.d12")
    return out


def _with_parent(side: Path, parent_out: Path, calc_id=None) -> None:
    """The run record ``side`` with ``run.parent`` naming ``parent_out`` (as the writers write it) and ``calc_id``."""
    import os as _os
    data = json.loads(side.read_text(encoding="utf-8"))
    rel = Path(_os.path.relpath(parent_out.resolve(), side.parent.resolve())).as_posix()
    data["run"]["parent"] = {"path": rel, "sha256": _sha(parent_out), "calc_id": calc_id}
    data["run"]["geometry_source_calc_id"] = calc_id
    side.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")


def _build_env(env, folder: Path, db: Path, cwd: Path) -> None:
    _mace(env, "analyze", "--extract-properties", folder, "--db-path", db, "--register", cwd=cwd)


def test_a_qe_child_registered_after_its_parent_takes_it(tmp_path):
    """T5: a QE input `mace next` wrote from a CRYSTAL run no database knew (its record's calc id null), submitted
    with --track after that run was built: its row takes the run as its geometry source."""
    import pytest
    from test_submitqe_template import FIXTURE_SITE
    pytest.importorskip("ase", reason="the QE writer needs ASE")
    proj = tmp_path / "proj"
    out = _diamond_opt(proj / "cry")
    fake = FakeSlurm(tmp_path / "fs")
    env = _code_env(tmp_path, fake)
    _mace(env, "next", "--batch", "--code", "qe", "--calc-type", "SP", "--output-dir", proj / "qe", out, cwd=proj)
    (pwi,) = (proj / "qe").glob("*.pwi")
    assert json.loads(pwi.with_suffix(".mace.json").read_text())["run"]["parent"]["calc_id"] is None
    _build_env(env, proj / "cry", proj / "materials.db", proj)
    site = tmp_path / "fake_site.toml"
    site.write_text(FIXTURE_SITE, encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    _mace(env, "submit", "--track", pwi.relative_to(proj), cwd=proj)
    db = proj / "materials.db"
    (row,) = [r for r in _rows(db) if r["code"] == "qe"]
    assert _named(db).get(row["geometry_source_calc_id"]) == "diamond_opt.out", (row["geometry_source_calc_id"],
                                                                                 row["settings_json"])


def _code_child(code: str, folder: Path, parent_out: Path, calc_id=None) -> Path:
    """A finished run of ``code`` (QE: route_parity's diamond OPT; LAMMPS: its diamond OPT) whose run record names
    ``parent_out`` as its parent: its output."""
    import route_parity
    if code == "qe":
        out = _qe_parent(folder)
    else:
        import pytest
        pytest.importorskip("ase", reason="the LAMMPS reader needs ASE")
        out = route_parity.parent_run("lammps", "default", "OPT", 3, folder).out
    _with_parent(out.with_suffix(".mace.json"), parent_out, calc_id)
    return out


def test_a_child_of_another_code_built_before_its_parent_gets_it_when_the_parent_is_built(tmp_path):
    """T5b: QE and LAMMPS children stored by a folder build before their CRYSTAL parent: the parent's build applies
    their records (a recorded edge, no lineage flag)."""
    proj = tmp_path / "proj"
    parent = _diamond_opt(proj / "cry")
    env = _code_env(tmp_path)
    db = proj / "materials.db"
    for code in ("qe", "lammps"):
        _code_child(code, proj / code, parent)
        _build_env(env, proj / code, db, proj)
    assert all(r["geometry_source_calc_id"] is None for r in _rows(db))
    _build_env(env, proj / "cry", db, proj)
    for code in ("qe", "lammps"):
        (row,) = [r for r in _rows(db) if r["code"] == code]
        assert _parent(db, row) == ("diamond_opt.out", None), (code, _parent(db, row))


# --- written twice, inferred then recorded, a parent never stored, an unreadable parent (T11-T14) ------------------

def test_a_deck_written_twice_has_the_record_of_its_last_write(tmp_path):
    """T11: the record follows the deck: written again from a changed output, it names that output's sha256."""
    w, deck, outs = _chain(tmp_path)
    first = _record(deck)["parent"]["sha256"]
    a = w / "opt" / "hBN_opt.out"
    a.write_text(a.read_text() + "\n")
    cli(tmp_path, "opt2d12", "--out-file", a, "--calc-type", "FREQ", "--non-interactive", "--output-dir", w / "freq")
    assert sorted(p.name for p in (w / "freq").glob("*.d12")) == [deck.name]
    assert _record(deck)["parent"]["sha256"] == _sha(a) != first
    assert sorted(p.name for p in (w / "freq" / (deck.stem + ".handoff")).iterdir()) == ["handoff.json"]


def test_an_inferred_edge_gives_way_to_the_record_and_stays(tmp_path):
    """T12: a row built while its record was away is inferred (A'); built again with the record back, it takes A,
    its lineage flag removed; a third build changes nothing."""
    import shutil
    w, deck, outs = _chain(tmp_path)
    deck.with_suffix(".out").write_text(L._later(outs["FREQ"], 25))
    held = tmp_path / "held"
    shutil.move(str(w / "freq" / (deck.stem + ".handoff")), str(held))
    _build(tmp_path, "w", "w/materials.db")
    db = w / "materials.db"
    name = deck.with_suffix(".out").name
    assert _parent(db, _of_output(db, name)) == (RESTART + ".out", "inferred")
    shutil.move(str(held), str(w / "freq" / (deck.stem + ".handoff")))
    _build(tmp_path, "w", "w/materials.db")
    assert _parent(db, _of_output(db, name)) == ("hBN_opt.out", None), _parent(db, _of_output(db, name))
    _build(tmp_path, "w", "w/materials.db")
    assert _parent(db, _of_output(db, name)) == ("hBN_opt.out", None)


def test_a_parent_never_stored_leaves_no_edge_and_blocks_the_inference(tmp_path):
    """T13: the FREQ built with A' but without A: no edge is made up, the record's parent is kept, and A' (the
    inference's answer) is not taken while the record is usable."""
    w, deck, outs = _chain(tmp_path)
    deck.with_suffix(".out").write_text(L._later(outs["FREQ"], 25))
    _build(tmp_path, "w/optg", "w/materials.db")
    _build(tmp_path, "w/freq", "w/materials.db")
    db = w / "materials.db"
    freq = _of_output(db, deck.with_suffix(".out").name)
    assert _parent(db, freq) == (None, None), _parent(db, freq)
    assert json.loads(freq["settings_json"])["parent"]["path"] == "../opt/hBN_opt.out"


def test_an_unreadable_parent_output_is_still_found_by_its_path(tmp_path):
    """T14: the parent's output unreadable when its child is built (mode 000): found by its path, its sha256 not
    checked; a record written from an output that cannot be read has a null sha256."""
    from mace.codes import parent_run
    w, deck, outs = _chain(tmp_path)
    deck.with_suffix(".out").write_text(L._later(outs["FREQ"], 25))
    for sub in ("opt", "optg"):
        _build(tmp_path, f"w/{sub}", "w/materials.db")
    a = w / "opt" / "hBN_opt.out"
    a.chmod(0o000)
    try:
        _build(tmp_path, "w/freq", "w/materials.db")
        written = parent_run.write_record(tmp_path / "x" / "x_sp.d12", a)
        assert json.loads(written.read_text())["parent"]["sha256"] is None
    finally:
        a.chmod(0o644)
    db = w / "materials.db"
    assert _parent(db, _of_output(db, deck.with_suffix(".out").name)) == ("hBN_opt.out", None)


# --- never its own parent, records naming each other, a submitted BAND, moved decks (T15-T18) ------------------------

def _opt_folder(root: Path, folder: Path):
    cli(root, "examples", "copy", "suite")
    src = root / "suite" / L.HBN
    L._run(folder, "hBN_opt", (src / "OPT" / "hBN_opt.d12").read_text(), (src / "OPT" / "hBN_opt.out").read_text())
    return src


def test_a_deck_written_beside_its_parent_is_never_its_own_parent(tmp_path):
    """T15: `cd run; mace opt2d12 --out-file X.out --calc-type FREQ; mace submit X_freq_*.d12` with no database
    before: the submitted row is the folder's only one, and is not its own parent."""
    run = tmp_path / "run"
    _opt_folder(tmp_path, run)
    fake = FakeSlurm(tmp_path / "fs")
    cli(tmp_path, "opt2d12", "--out-file", "hBN_opt.out", "--calc-type", "FREQ", "--non-interactive", cwd=run)
    (deck,) = [p for p in run.glob("hBN_opt_freq*.d12")]
    assert _record(deck)["parent"]["path"] == "hBN_opt.out"
    cli(tmp_path, "submit", deck.name, fake=fake, cwd=run)
    (row,) = _rows(run / "materials.db")
    assert row["geometry_source_calc_id"] is None and row["prerequisite_calc_id"] is None, row
    # an SP written from the same output into another folder, submitted into the same database: the parent's
    # folder holds one row (the FREQ, no output yet), which is not its parent
    cli(tmp_path, "opt2d12", "--out-file", "hBN_opt.out", "--calc-type", "SP", "--non-interactive", "--output-dir",
        tmp_path / "run2", cwd=run)
    (sp,) = (tmp_path / "run2").glob("*.d12")
    cli(tmp_path, "submit", sp, fake=fake, cwd=run)
    assert [(r["geometry_source_calc_id"], r["prerequisite_calc_id"]) for r in _rows(run / "materials.db")] == \
        [(None, None)] * 2, _rows(run / "materials.db")
    _no_db_above(tmp_path)


def _mutual(a_deck: Path, a_out: Path, b_deck: Path, b_out: Path) -> None:
    """Records naming each other: ``a_deck``'s parent is ``b_out``, ``b_deck``'s is ``a_out``."""
    from mace.codes import parent_run
    parent_run.write_record(a_deck, b_out)
    parent_run.write_record(b_deck, a_out)


def test_records_naming_each_other_make_one_edge_and_a_line(tmp_path):
    """T16: two decks whose records name each other's output: one edge, and one line naming both rows for the
    other, through a folder build and through `mace submit` with the job's callback."""
    src = _opt_folder(tmp_path, tmp_path / "w" / "opt")
    w = tmp_path / "w"
    L._run(w / "optg", RESTART, (src / "OPT" / "hBN_opt.d12").read_text(),
           L._later(L._from_final((src / "OPT" / "hBN_opt.out").read_text()), 23))
    _mutual(w / "opt" / "hBN_opt.d12", w / "opt" / "hBN_opt.out", w / "optg" / f"{RESTART}.d12",
            w / "optg" / f"{RESTART}.out")
    said = [_build_said(tmp_path, f"w/{sub}") for sub in ("optg", "opt")]
    db = w / "materials.db"
    edges = [r for r in _rows(db) if r["geometry_source_calc_id"] or r["prerequisite_calc_id"]]
    assert len(edges) == 1, [(_named(db)[r["calc_id"]], _parent(db, r)) for r in _rows(db)]
    assert sum(t.count("whose own parent is") for t in said) == 1, said[-1][-3000:]

    fake = FakeSlurm(tmp_path / "fs")
    v = tmp_path / "v"
    for sub, stem in (("x", "hBN_opt"), ("y", RESTART)):
        (v / sub).mkdir(parents=True)
        (v / sub / f"{stem}.d12").write_text((src / "OPT" / "hBN_opt.d12").read_text())
    x, y = v / "x" / "hBN_opt.d12", v / "y" / f"{RESTART}.d12"
    _mutual(x, x.with_suffix(".out"), y, y.with_suffix(".out"))
    x.with_suffix(".out").write_text((src / "OPT" / "hBN_opt.out").read_text())   # the parent of y's record
    cli(tmp_path, "submit", "x/hBN_opt.d12", fake=fake, cwd=v)
    cli(tmp_path, "submit", f"y/{RESTART}.d12", fake=fake, cwd=v)
    db = v / "materials.db"
    (xr,) = _of_input(db, x)
    _ends(tmp_path, fake, x, db, xr, (src / "OPT" / "hBN_opt.out").read_text(), "COMPLETED")
    edges = [r for r in _rows(db) if r["geometry_source_calc_id"]]
    assert len(edges) == 1 and Path(edges[0]["input_file"]).name == y.name, [(r["input_file"], _parent(db, r))
                                                                              for r in _rows(db)]


def _build_said(root: Path, folder: str) -> str:
    p = cli(root, "analyze", "--extract-properties", folder, "--db-path", "w/materials.db", "--register")
    return p.stdout + p.stderr


def test_a_submitted_band_takes_its_scf_as_its_prerequisite(tmp_path):
    """T17: `mace submit` of a BAND deck opt2d3 wrote: rc 0, its prerequisite the SP its record names (stored by its
    own update: the run-columns writer refuses that column)."""
    import pytest
    from mace.database.materials import MaterialDatabase
    w, src = _sp_pair(tmp_path)
    for sub in ("sp", "sp2"):
        _build(tmp_path, f"w/{sub}", "w/materials.db")
    cli(tmp_path, "opt2d3", "-i", w / "sp" / "hBN_sp.out", "-t", "BAND", "--non-interactive", "--output-dir",
        w / "band")
    (deck,) = (w / "band").glob("*.d3")
    fake = FakeSlurm(tmp_path / "fs")
    cli(tmp_path, "submit", deck.relative_to(w), fake=fake, cwd=w)
    db = w / "materials.db"
    (row,) = _of_input(db, deck)
    assert _named(db).get(row["prerequisite_calc_id"]) == "hBN_sp.out", row
    with pytest.raises(ValueError):
        MaterialDatabase(str(db)).store_run_columns(row["calc_id"], prerequisite_calc_id=row["prerequisite_calc_id"])


def test_a_deck_moved_deeper_or_renamed_is_inferred(tmp_path):
    """T18: a deck moved with its folder one level deeper (into A's folder: its record's path names no file there)
    and a deck renamed (its record left under the old stem) are inferred as before."""
    import shutil
    w, deck, outs = _chain(tmp_path)
    deck.with_suffix(".out").write_text(L._later(outs["FREQ"], 25))
    shutil.move(str(w / "freq"), str(w / "opt" / "freq"))
    moved = w / "opt" / "freq" / deck.name
    _build(tmp_path, "w", "w/materials.db")
    db = w / "materials.db"
    # the inference's own answer for a run in A's tree: A (A' lies outside it)
    assert _parent(db, _of_output(db, moved.with_suffix(".out").name)) == ("hBN_opt.out", "inferred")
    r = tmp_path / "r"
    w2, deck2, outs2 = _chain(r)
    deck2.rename(deck2.with_name("hBN_freq_renamed.d12"))
    deck2.with_name("hBN_freq_renamed.out").write_text(L._later(outs2["FREQ"], 25))
    _build(r, "w", "w/materials.db")
    db2 = w2 / "materials.db"
    assert _parent(db2, _of_output(db2, "hBN_freq_renamed.out")) == (RESTART + ".out", "inferred")


# --- calc ids of another database (T23) ------------------------------------------------------------------------------

def test_calc_ids_of_another_database_never_reach_a_column(tmp_path):
    """T23: a tree whose record carries the calc id of a first materials.db, copied beside a second one: built into
    it, the FREQ takes the second database's A (by its path); a recorded id that names another run of the second
    database is not taken; a copy without A is inferred; the deck submitted into ./materials.db takes that A."""
    import shutil
    w, deck, outs = _chain(tmp_path)
    _build(tmp_path, "w/opt", "w/materials.db")
    first = _of_output(w / "materials.db", "hBN_opt.out")["calc_id"]
    cli(tmp_path, "opt2d12", "--out-file", w / "opt" / "hBN_opt.out", "--calc-type", "FREQ", "--non-interactive",
        "--output-dir", w / "freq")
    assert _record(deck)["parent"]["calc_id"] == first
    deck.with_suffix(".out").write_text(L._later(outs["FREQ"], 25))
    t2 = tmp_path / "t2"
    shutil.copytree(w, t2, ignore=shutil.ignore_patterns("materials.db*"))
    for sub in ("opt", "optg"):
        _build(tmp_path, f"t2/{sub}", "t2/materials.db")
    db = t2 / "materials.db"
    a, ag = (_of_output(db, n)["calc_id"] for n in ("hBN_opt.out", RESTART + ".out"))
    assert first not in (a, ag)
    rec = t2 / "freq" / (deck.stem + ".handoff") / "handoff.json"
    data = json.loads(rec.read_text())
    data["parent"]["calc_id"] = data["geometry_source_calc_id"] = ag        # an id of this database, another run
    rec.write_text(json.dumps(data))
    _build(tmp_path, "t2/freq", "t2/materials.db")
    freq = _of_output(db, deck.with_suffix(".out").name)
    assert freq["geometry_source_calc_id"] == a, (_parent(db, freq), first)
    ids = {r["calc_id"] for r in _rows(db)}
    assert all(r[c] in ids for r in _rows(db) for c in ("geometry_source_calc_id", "prerequisite_calc_id") if r[c])
    t3 = tmp_path / "t3"
    shutil.copytree(w, t3, ignore=shutil.ignore_patterns("materials.db*", "opt"))
    _build(tmp_path, "t3", "t3/materials.db")
    db3 = t3 / "materials.db"
    assert _parent(db3, _of_output(db3, deck.with_suffix(".out").name)) == (RESTART + ".out", "inferred")
    fake = FakeSlurm(tmp_path / "fs")
    cli(tmp_path, "submit", f"freq/{deck.name}", fake=fake, cwd=t2)
    sub = [r for r in _of_input(db, deck) if r["status"] == "submitted"]
    assert len(sub) == 1 and sub[0]["geometry_source_calc_id"] == a, sub


# --- the sidecar's recorded id in a folder build (the record of another code) -----------------------------------------

def test_without_a_connection_the_run_record_row_is_as_before(tmp_path):
    """`code_run_row` without a database connection: the sidecar's recorded calc id stays a column and its parent
    a setting, as the record has them; no edge is resolved."""
    from mace import codes
    from mace.database.run_record import code_run_row
    proj = tmp_path / "proj"
    parent = _diamond_opt(proj / "cry")
    out = _code_child("qe", proj / "qe", parent, calc_id="zz_OPT_20260101_000000000")
    rec = code_run_row(codes.get("qe"), out.with_suffix(".pwi"))
    assert rec["columns"]["geometry_source_calc_id"] == "zz_OPT_20260101_000000000"
    assert rec["settings"]["parent"]["calc_id"] == "zz_OPT_20260101_000000000"
    assert rec.get("edge") is None


def _failed_lammps(folder: Path) -> Path:
    from test_db_build_failed_runs import _lammps_failed
    _lammps_failed(folder)
    (side,) = folder.glob("*.mace.json")
    return side


def test_failed_runs_of_another_code_keep_the_edge_their_record_names(tmp_path):
    """A failed QE run and a failed LAMMPS run whose run records name a stored CRYSTAL parent by its calc id: the
    folder build stores that edge (it did before; it is now checked in this database)."""
    from test_db_build_failed_runs import F13A
    proj = tmp_path / "proj"
    parent = _diamond_opt(proj / "cry")
    env = _code_env(tmp_path)
    db = proj / "materials.db"
    _build_env(env, proj / "cry", db, proj)
    cid = _of_output(db, "diamond_opt.out")["calc_id"]
    out = _code_child("qe", proj / "qef", parent, calc_id=cid)
    for extra in out.parent.glob(out.stem + "*.xml"):
        extra.unlink()
    out.write_text(F13A.read_text())
    _with_parent(_failed_lammps(proj / "lmpf"), parent, calc_id=cid)
    for sub in ("qef", "lmpf"):
        _build_env(env, proj / sub, db, proj)
    for code in ("qe", "lammps"):
        (row,) = [r for r in _rows(db) if r["code"] == code]
        assert row["status"] == "failed" and row["geometry_source_calc_id"] == cid, (code, row["status"], row[
            "geometry_source_calc_id"])


def test_a_run_record_naming_another_database_is_checked_in_this_one(tmp_path):
    """QE and LAMMPS runs whose records name the calc id of a first materials.db, copied beside a second: built there
    without their parent, no edge (never the first database's id); with the parent built, the second database's."""
    import shutil
    proj = tmp_path / "proj"
    parent = _diamond_opt(proj / "cry")
    env = _code_env(tmp_path)
    _build_env(env, proj / "cry", proj / "materials.db", proj)
    first = _of_output(proj / "materials.db", "diamond_opt.out")["calc_id"]
    for code in ("qe", "lammps"):
        _code_child(code, proj / code, parent, calc_id=first)
    two = tmp_path / "two"
    shutil.copytree(proj, two, ignore=shutil.ignore_patterns("materials.db*"))
    db = two / "materials.db"
    for code in ("qe", "lammps"):
        _build_env(env, two / code, db, two)
    assert all(r["geometry_source_calc_id"] is None for r in _rows(db)), [(r["code"], r["geometry_source_calc_id"])
                                                                         for r in _rows(db)]
    _build_env(env, two / "cry", db, two)
    second = _of_output(db, "diamond_opt.out")["calc_id"]
    for code in ("qe", "lammps"):
        (row,) = [r for r in _rows(db) if r["code"] == code]
        assert row["geometry_source_calc_id"] == second != first, (code, row["geometry_source_calc_id"])


def test_a_completed_run_records_its_edge_once(tmp_path):
    """A completed QE run whose record names its stored parent: the edge is stored when the row is made; the build's
    later pass finds it there and changes nothing (no flag, no refusal line); a second build keeps it."""
    proj = tmp_path / "proj"
    parent = _diamond_opt(proj / "cry")
    env = _code_env(tmp_path)
    db = proj / "materials.db"
    _build_env(env, proj / "cry", db, proj)
    cid = _of_output(db, "diamond_opt.out")["calc_id"]
    _code_child("qe", proj / "qe", parent, calc_id=cid)
    for _ in range(2):
        p = _mace(env, "analyze", "--extract-properties", proj / "qe", "--db-path", db, "--register", cwd=proj)
        assert "no parent stored" not in p.stdout + p.stderr
        (row,) = [r for r in _rows(db) if r["code"] == "qe"]
        assert row["geometry_source_calc_id"] == cid and "lineage" not in json.loads(row["flags_json"] or "{}")


# --- MCP's written list and the GUI Submit preview (T8, T22) ---------------------------------------------------------

def _hbn_opt_files(folder: Path) -> None:
    import lzma
    src = REPO_ROOT / "examples" / "suite" / L.HBN / "OPT"
    folder.mkdir(parents=True)
    (folder / "hBN_opt.d12").write_bytes((src / "hBN_opt.d12").read_bytes())
    (folder / "hBN_opt.out").write_bytes(lzma.decompress((src / "hBN_opt.out.xz").read_bytes()))


def test_mcp_names_the_record_among_the_files_it_wrote(tmp_path):
    """T8: `setup_d12_write` on a CRYSTAL run lists the deck's record among the files it wrote (MCP's `written`
    names every file it changed)."""
    from test_mcp_next_options import _env as mcp_env, _ok
    from test_mcp_server import Client
    root = tmp_path / "root"
    _hbn_opt_files(root / "opt")
    c = Client(root, "--transport", "builtin", env=mcp_env(tmp_path))
    c.initialize()
    try:
        sc = _ok(c.call("setup_d12_write", {"structure": "opt/hBN_opt.out", "template": "high_accuracy_sp",
                                             "output_dir": "sp"}))
    finally:
        assert c.close() == 0
    (deck,) = (root / "sp").glob("*.d12")
    rec = f"sp/{deck.stem}.handoff/handoff.json"
    assert any(w.endswith(rec) for w in sc["written"]), sc["written"]
    assert _record(deck)["parent"]["path"] == "../opt/hBN_opt.out"


def test_the_submit_preview_copies_the_record_with_its_deck(tmp_path):
    """T22: the GUI Submit preview stages the deck's record with the deck (Preview == submit: `mace submit` reads it),
    byte for byte."""
    from mace.gui import submit as sub
    w, deck, outs = _chain(tmp_path)
    sel = sub.selection(w, [deck])
    items, _size = sub.stage_plan(sel, w)
    rec = deck.parent / (deck.stem + ".handoff") / "handoff.json"
    assert (rec, "file") in items, items
    sub.stage(sel, w, tmp_path / "mirror")
    copied = tmp_path / "mirror" / rec.relative_to(w)
    assert copied.read_bytes() == rec.read_bytes()
