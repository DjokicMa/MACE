"""A follow-up registered by ``mace submit --track`` in a second ``materials.db``, whose parent record carries the
calc id the parent has in a first one (the tree was copied beside the second database), and completed through the
job's own callback (``manager.py --callback-mode completion``, not a folder build): its row ends with the second
database's parent as its edge, whatever the code of the run, and never names a row the database does not hold.

Inputs: the parent is a CRYSTAL diamond OPT (QE and LAMMPS children, their run records naming it) or the example
suite's hBN OPT (the CRYSTAL FREQ deck ``mace opt2d12`` writes from it). Every case runs ``mace_cli`` and the
callback as subprocesses with HOME and the XDG folders inside its own folder, and SLURM stubbed out
(``fake_slurm``).
"""
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_uxr2_LIN_restart_lineage as L  # noqa: E402
import test_uxr2_LINB_record as R  # noqa: E402
from fake_slurm import FakeSlurm  # noqa: E402

INPUT_SUFFIX = {"qe": ".pwi", "lammps": ".lmp"}


def _edges(db: Path, calc_id: str):
    """(the row's geometry source, every calc id of the database)."""
    rows = R._rows(db)
    (row,) = [r for r in rows if r["calc_id"] == calc_id]
    return row["geometry_source_calc_id"], {r["calc_id"] for r in rows}


def _complete(tmp_path, fake: FakeSlurm, env: dict, row: dict, cwd: Path, db: Path) -> None:
    """The job of ``row`` leaves the queue COMPLETED (ended now); its callback records it."""
    job = row["slurm_job_id"]
    fake.remove_record(job)
    fake.update(sacct={job: [[job, "COMPLETED", datetime.now().strftime("%Y-%m-%dT%H:%M:%S")]]})
    p = subprocess.run([sys.executable, str(R.MANAGER), "--callback-mode", "completion", "--db-path", str(db)],
                       cwd=str(cwd), env=dict(env, PYTHONPATH=str(R.REPO_ROOT), MACE_HOME=str(R.REPO_ROOT)),
                       capture_output=True, text=True, timeout=R.TIMEOUT, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_a_run_of_another_code_completed_by_its_callback_keeps_this_databases_parent(tmp_path, code):
    pytest.importorskip("ase", reason="the QE writer and the LAMMPS reader need ASE")
    from test_submitqe_template import FIXTURE_SITE
    proj = tmp_path / "proj"
    parent = R._diamond_opt(proj / "cry")
    env = R._code_env(tmp_path)
    R._build_env(env, proj / "cry", proj / "materials.db", proj)
    first = R._of_output(proj / "materials.db", "diamond_opt.out")["calc_id"]
    out = R._code_child(code, proj / code, parent, calc_id=first)
    two = tmp_path / "two"
    shutil.copytree(proj, two, ignore=shutil.ignore_patterns("materials.db*"))
    db = two / "materials.db"
    R._build_env(env, two / "cry", db, two)             # the parent, under this database's own calc id
    second = R._of_output(db, "diamond_opt.out")["calc_id"]
    assert second != first
    out2 = two / code / out.name
    inp = out2.with_suffix(INPUT_SUFFIX[code])
    assert inp.is_file() and inp.with_suffix(".mace.json").is_file(), sorted(p.name for p in out2.parent.iterdir())
    fake = FakeSlurm(tmp_path / "fs")
    env = R._code_env(tmp_path, fake)
    site = tmp_path / "fake_site.toml"
    site.write_text(FIXTURE_SITE, encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    held = out2.read_bytes()
    out2.unlink()                                       # the output is written by the job, after the submission
    R._mace(env, "submit", "--track", inp.relative_to(two), cwd=two)
    (row,) = [r for r in R._rows(db) if Path(r["input_file"] or "").name == inp.name]
    assert row["status"] == "submitted" and row["geometry_source_calc_id"] == second, row
    out2.write_bytes(held)
    _complete(tmp_path, fake, env, row, inp.parent, db)
    done = next(r for r in R._rows(db) if r["calc_id"] == row["calc_id"])
    edge, ids = _edges(db, row["calc_id"])
    assert done["status"] == "completed", done
    assert edge == second and edge in ids, (code, edge, first, second)


def test_a_crystal_deck_completed_by_its_callback_keeps_this_databases_parent(tmp_path):
    w, deck, outs = R._chain(tmp_path)
    R._build(tmp_path, "w/opt", "w/materials.db")
    first = R._of_output(w / "materials.db", "hBN_opt.out")["calc_id"]
    R.cli(tmp_path, "opt2d12", "--out-file", w / "opt" / "hBN_opt.out", "--calc-type", "FREQ", "--non-interactive",
          "--output-dir", w / "freq")
    assert R._record(deck)["parent"]["calc_id"] == first
    t2 = tmp_path / "t2"
    shutil.copytree(w, t2, ignore=shutil.ignore_patterns("materials.db*"))
    R._build(tmp_path, "t2/opt", "t2/materials.db")
    db = t2 / "materials.db"
    a = R._of_output(db, "hBN_opt.out")["calc_id"]
    assert a != first
    fake = FakeSlurm(tmp_path / "fs")
    R.cli(tmp_path, "submit", f"freq/{deck.name}", fake=fake, cwd=t2)
    deck2 = t2 / "freq" / deck.name
    (row,) = R._of_input(db, deck2)
    assert row["status"] == "submitted" and row["geometry_source_calc_id"] == a, row
    R._ends(tmp_path, fake, deck2, db, row, L._later(outs["FREQ"], 25), "COMPLETED")
    done = next(r for r in R._rows(db) if r["calc_id"] == row["calc_id"])
    edge, ids = _edges(db, row["calc_id"])
    assert done["status"] == "completed", done
    assert edge == a and edge in ids, (edge, first, a)
    R._no_db_above(tmp_path)
