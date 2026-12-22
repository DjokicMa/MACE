"""A served folder whose databases name files outside it (or in a hidden folder), and a hook that sees every read of
them, for test_recorded_paths_every_route_api.py.

The hook is ``sys.addaudithook`` in a ``sitecustomize`` on the PYTHONPATH of the server, so its pool workers and the
commands it starts have it too. It logs each event (open, listdir, scandir, a program's arguments ...) with an argument
below ``AWAY``, with MACE's own frames of the call. SQLite opens its files itself: its event is ``sqlite3.connect``,
with the database's path or URI (MACE attaches no database). A memory map needs a file opened in Python first.

It also logs each path that the rule refuses ("refused"), whoever asks: ``recorded_files.InFolder``, or a caller of
``roots.recorded`` itself."""
import json
import lzma
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import guiharness as H
from helpers import copy_database, mace_env

SUITE = H.REPO_ROOT / "examples" / "suite"
#: the folder name every file outside or hidden lies below: in no other path
AWAY = "zqaway"
#: the first word of the k-th file, and the last decimals of its numbers
WORD, DIGITS = "ZQWORD{:03d}", "9{:03d}73"
#: a number's digits, and how many make one that no other number has by chance
NUMBER, LONG = re.compile(r"(?<![\d.])-?\d*\.\d+"), 9

HOOK = '''"""Test only: log every event that touches a file below {away!r}, and every path the rule refuses."""
import os
import sys
import threading
import traceback
from importlib.machinery import PathFinder

_busy = threading.local()
_LOG = os.open({log!r}, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)


def _text(a):
    if isinstance(a, bytes):
        return os.fsdecode(a)
    if isinstance(a, (list, tuple)):
        return " ".join(_text(x) for x in a)
    return str(a) if isinstance(a, (str, os.PathLike)) else ""


def _line(event, text):
    at = [f"{{f.filename.split(os.sep + 'mace' + os.sep, 1)[1]}}:{{f.name}}" for f in traceback.extract_stack()
          if os.sep + "mace" + os.sep in f.filename]
    os.write(_LOG, ("\\t".join([event, text.replace("\\n", " ")[:400], " > ".join(at[-7:])]) + "\\n").encode())


def _hook(event, args):
    if event not in {events!r} or getattr(_busy, "on", False):
        return
    _busy.on = True
    try:
        text = _text(args[1] if event == "subprocess.Popen" else args[:2])
        if event != "subprocess.Popen" and text and not os.path.isabs(text):
            text = os.path.join(os.getcwd(), text)
        if {away!r} in text:
            _line(event, text)
    except Exception:
        pass
    finally:
        _busy.on = False


class _Rule:
    """The two modules of the rule, wrapped as they are imported."""
    names = ("mace.utils.recorded_files", "mace.gui.roots")

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        spec = PathFinder.find_spec(name, path) if name in cls.names else None
        if spec is None:
            return None
        load = spec.loader.exec_module

        def wrapped(module):
            load(module)
            if name == cls.names[0]:
                ask = module.InFolder.__call__

                def call(self, path):
                    ok = ask(self, path)
                    if not ok:
                        _line("refused", str(path))
                    return ok
                module.InFolder.__call__ = call
            else:
                plain = module.recorded

                def recorded(root, path):
                    got = plain(root, path)
                    if got[0] is None and sys._getframe(1).f_globals.get("__name__") != cls.names[0]:
                        _line("refused", str(path))
                    return got
                module.recorded = recorded
        spec.loader.exec_module = wrapped
        return spec


sys.meta_path.insert(0, _Rule)
os.write(_LOG, ("start\\t" + " ".join(getattr(sys, "orig_argv", [])).replace("\\n", " ")[:300]
               + f"\\t{{os.getppid()}} {{'rule' if 'MACE_RECORDED_ROOT' in os.environ else 'no rule'}}\\n").encode())
sys.addaudithook(_hook)
'''
EVENTS = ("open", "os.listdir", "os.scandir", "os.link", "os.symlink", "os.rename", "os.remove", "os.truncate",
          "shutil.copyfile", "shutil.copytree", "shutil.move", "subprocess.Popen", "sqlite3.connect")

#: {folder below runs/ or here/: the suite's folder}: a run of each kind whose stored arrays or values MACE shows
RUNS = {**{f"runs/{k.lower().replace('+', '-')}": f"2-dense-3d/diamond/{k}" for k in
           ("BAND", "DOSS", "COOP", "TRANSPORT", "FREQ", "CHARGE+POTENTIAL", "XFAC", "PHONON_BAND", "PHONON_DOS", "OPT",
            "ELASTIC", "EOS", "ORBITALS")},
        "runs/afm1": "2-dense-3d/NiO/MAGNETIC/NiO/AFM-1", "runs/fm": "2-dense-3d/NiO/MAGNETIC/NiO/FM",
        "runs/md": "lammps/2-dense-3d/diamond/MD", "runs/qe": "qe/2-dense-3d/diamond/SP",
        # the runs in the folder: their relatives, and the files their stored arrays name, are away
        "here/sp": "2-dense-3d/diamond/SP", "here/band": "2-dense-3d/diamond/BAND",
        "here/phonon": "2-dense-3d/diamond/PHONON_BAND", "here/afm2": "2-dense-3d/NiO/MAGNETIC/NiO/AFM-2"}
JOB = "#!/bin/bash\n#SBATCH --ntasks=4\n#SBATCH --mem=5G\n#SBATCH --time=01:00:00\necho {}\n"
FAILED = " ERROR **** {0} **** {0} message\n"


def unpack(src: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            (dest / (f.stem if f.suffix == ".xz" else f.name)).write_bytes(
                lzma.decompress(f.read_bytes()) if f.suffix == ".xz" else f.read_bytes())


def extracted(tmp: Path) -> Path:
    """The runs of ``RUNS`` and the database ``mace analyze`` makes of them."""
    root = tmp / "made"
    for rel, src in RUNS.items():
        unpack(SUITE / src, root / rel)
    env = mace_env(tmp, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(root), "--db-path", str(root / "materials.db"), "--register"], cwd=str(root), env=env,
                       capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return root


def _numbers(text: str):
    """The significant digits of each long number of a text (the same in 0.0123 and 1.23E-02)."""
    return {d for d in (n.replace("-", "").replace(".", "").strip("0") for n in NUMBER.findall(text)) if len(d) >= LONG}


class Marks:
    """The word and the numbers of each file below ``AWAY`` that no other file has."""

    def __init__(self):
        self.files, self.numbers = [], {}

    def mark(self, path: Path):
        """Give a text file its word (in its first line where the format allows it) and its digits."""
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            return
        k = len(self.files)
        self.files.append(path)
        word, digits = WORD.format(k), DIGITS.format(k)
        own = _numbers(text)
        text = re.sub(r"(-?\d+\.\d*)\d{5}(?=[\sE])", lambda m: m.group(1) + digits, text)
        for d in _numbers(text) - own:
            self.numbers.setdefault(d, k)
        if path.suffix == ".json":
            doc = json.loads(text)
            text = json.dumps({**doc, "zq": word} if isinstance(doc, dict) else [*doc, word])
        elif path.suffix in (".d12", ".d3"):
            text = "\n".join([word, *text.split("\n")[1:]])
        elif path.suffix in (".f25", ".CUBE", ".xyz", ".extxyz", ".lammpstrj"):
            text += f"{word}\n"
        else:
            first, _, rest = text.partition("\n")
            text = f"{first} {word}\n{rest}{word}\n"
        path.write_text(text)

    def in_text(self, text: str):
        """The files whose word or digits are in an answer."""
        found = {int(m) for m in re.findall(r"ZQWORD(\d{3})", text)}
        found |= {self.numbers[d] for d in _numbers(text) if d in self.numbers}
        return sorted(str(self.files[k]) if k < len(self.files) else f"{AWAY}/a database" for k in found)


def replace_paths(db: Path, old: str, new: str):
    """``old`` for ``new`` in every text of every table: a database whose recorded paths are elsewhere."""
    with sqlite3.connect(db) as c:
        for (table,) in c.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall():
            for col in [r[1] for r in c.execute(f'PRAGMA table_info("{table}")') if r[2].upper() in ("TEXT", "VARCHAR")]:
                c.execute(f'UPDATE "{table}" SET "{col}" = REPLACE("{col}", ?, ?) WHERE "{col}" LIKE ?', (old, new, f"%{old}%"))
        c.commit()
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.close()


def sql(db: Path, text: str, *args):
    with sqlite3.connect(db) as c:
        got = c.execute(text, args).fetchall()
    c.close()
    return got


def fill(made: Path, root: Path, away: Path) -> Marks:
    """``root``: the shipped demo folder, the runs of ``here/`` and the database of all runs, whose ``runs/`` are below
    ``away``. Every run is recorded as finished; one more is recorded as failed, one as submitted (its job left the
    queue), one as running, and a "graphite" is a reference that says its functional in its output only."""
    from mace.database import arrays as A
    from mace.database.materials import MaterialDatabase
    shutil.copytree(H.EXAMPLES, root, dirs_exist_ok=True)
    shutil.copytree(made / "here", root / "here")
    shutil.copytree(made / "runs", away / "runs")
    db = root / "materials.db"
    db.unlink()
    copy_database(made / "materials.db", db)
    replace_paths(db, str(made / "runs"), str(away / "runs"))
    replace_paths(db, str(made), str(root))
    ids = {Path(o).parent.name + "/" + Path(o).stem: (i, m)
           for i, m, o in sql(db, "SELECT calc_id, material_id, output_file FROM calculations WHERE output_file IS NOT NULL")}
    sp, mid = ids["sp/diamond_sp"]
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET status = 'completed', completed_at = '2026-10-15T08:00:00', work_dir = "
                  "rtrim(output_file, replace(output_file, '/', ''))")
        c.execute("UPDATE calculations SET prerequisite_calc_id = ? WHERE material_id = ? AND calc_id != ?", (sp, mid, sp))
        # the stored arrays of a run in the folder name files elsewhere
        for name in ("band", "phonon"):
            for cid, out in c.execute("SELECT calc_id, output_file FROM calculations WHERE output_file LIKE ?",
                                      (f"%/here/{name}/%",)).fetchall():
                (away / "arrays" / name).mkdir(parents=True)
                for f in (root / "here" / name).iterdir():
                    shutil.copy(f, away / "arrays" / name / f.name)
                    if f.suffix in (".DAT", ".f25"):
                        f.unlink()
                m = c.execute("SELECT material_id FROM calculations WHERE calc_id = ?", (cid,)).fetchone()[0]
                for (array,) in c.execute("SELECT property_name FROM property_arrays WHERE calc_id = ?", (cid,)).fetchall():
                    got = A.load(c, cid, array)
                    if got is not None and (got.attrs or {}).get("file"):
                        A.store(c, m, cid, array, got.values,
                                {**got.attrs, "file": str(away / "arrays" / name / Path(got.attrs["file"]).name)})
        freq = ids["freq/diamond_freq"][0]
        cols = ", ".join(r[1] for r in c.execute("PRAGMA table_info(materials)") if r[1] != "material_id")
        c.execute(f"INSERT INTO materials (material_id, {cols}) SELECT 'graphite', {cols} FROM materials WHERE material_id = ?",
                  (mid,))
        c.execute("UPDATE calculations SET material_id = 'graphite' WHERE calc_id = ?", (freq,))
        c.execute("DELETE FROM properties WHERE calc_id = ? AND property_name IN "
                  "('dft_functional', 'basis_set', 'primitive_volume', 'primitive_cell_volume')", (freq,))
        c.execute("DELETE FROM properties WHERE calc_id = ?", (ids["fm/" + next(k for k in ids if k.startswith("fm/"))[3:]][0],))
    c.close()
    store = MaterialDatabase(str(db))
    for name, status, job in (("bad", "failed", "801"), ("gone", "submitted", "802"), ("busy", "running", "803")):
        at = away / "jobs" / name
        at.mkdir(parents=True)
        shutil.copy(root / "here" / "sp" / "diamond_sp.d12", at / f"{name}.d12")
        (at / f"{name}.sh").write_text(JOB.format(name))
        (at / f"{name}.out").write_text(FAILED.format(name) if name != "busy" else
                                        "\n".join((away / "runs/opt/diamond_opt.out").read_text().split("\n")[:3000]))
        cid = store.create_calculation(mid, "SP", input_file=str(at / f"{name}.d12"), work_dir=str(at),
                                       settings={"run_mode": "submitted"})
        sql(db, "UPDATE calculations SET status = ?, slurm_job_id = ?, output_file = ?, job_script = ?, error_type = ?, "
                "created_at = '2026-10-15T08:00:00', submitted_at = '2026-10-15T08:00:00' WHERE calc_id = ?", status, job,
            str(at / f"{name}.out"), str(at / f"{name}.sh"), "memory_error" if name == "bad" else None, cid)
    # a deck in the folder, submitted before: the output of that row is elsewhere, and its job left the queue
    shutil.copy(root / "here" / "sp" / "diamond_sp.d12", root / "top.d12")
    (away / "jobs" / "again").mkdir()
    (away / "jobs" / "again" / "top.out").write_text(FAILED.format("again"))
    cid = store.create_calculation(mid, "SP", input_file=str(root / "top.d12"), work_dir=str(root),
                                   settings={"run_mode": "submitted"})
    sql(db, "UPDATE calculations SET status = 'submitted', slurm_job_id = '804', output_file = ?, "
            "created_at = '2026-10-15T08:00:00', submitted_at = '2026-10-15T08:00:00' WHERE calc_id = ?",
        str(away / "jobs" / "again" / "top.out"), cid)
    # a reference energy's saved run is a file
    (away / "refs").mkdir()
    shutil.copy(root / "here" / "sp" / "diamond_sp.out", away / "refs" / "saved.out")
    shutil.copy(root / "here" / "sp" / "diamond_sp.d12", away / "refs" / "saved.d12")
    sql(db, "INSERT INTO properties (material_id, calc_id, property_category, property_name, property_value_text, "
            "extracted_at) VALUES (?, ?, 'x', 'reference_runs', ?, '2026-10-15')", mid, sp,
        json.dumps({"formation_energy": {"elements": [{"file": str(away / "refs" / "saved.out")}]}}))
    for f in ("DOSS.DAT", "f25"):                               # the band's DOS beside a recorded output, by its stem
        src = next((away / "runs/doss").glob(f"*.{f}"), None)
        if src is not None:
            shutil.copy(src, away / "arrays" / f"diamond_band.{f}")
    named_in_files(root, away)
    marks = Marks()
    for f in sorted(away.rglob("*")):
        if f.is_file():
            marks.mark(f)
    sql(db, "PRAGMA wal_checkpoint(TRUNCATE)")
    os.utime(db)
    return marks


#: workflows whose database is elsewhere: by a path in the plan, by a path with "..", by a linked context folder
PLANS = {"absolute": "workflow_20260101_000001", "above": "workflow_20260101_000002", "linked": "workflow_20260101_000003"}


def named_in_files(root: Path, away: Path):
    """Files of the folder that name something elsewhere, as a database does: a workflow's plan (its database), a
    batch.json (its decks), a displacement set (its jobs) and a deck's parent record."""
    from mace.database.materials import MaterialDatabase
    (root / "plans" / "workflow_configs").mkdir(parents=True)
    for how, wid in PLANS.items():
        at = away / "plans" / how
        at.mkdir(parents=True)
        db = MaterialDatabase(str(at / "materials.db"))
        db.create_material(WORD.format(990), "MgO", source_type="d12", source_file="a.d12")
        db.create_calculation(WORD.format(990), "OPT", input_file="a.d12", work_dir=str(at), settings={"workflow_id": wid})
        sql(at / "materials.db", "PRAGMA journal_mode = DELETE")
        plan = {"workflow_id": wid, "workflow_sequence": ["OPT", "SP"], "isolation_mode": "shared", "input_files": {}}
        if how == "linked":
            (root / "plans" / f".mace_context_{wid}").symlink_to(at)
        else:
            plan["database"] = str(at / "materials.db") if how == "absolute" else \
                os.path.relpath(at / "materials.db", root / "plans")
        (root / "plans" / "workflow_configs" / f"workflow_plan_{wid[9:]}.json").write_text(json.dumps(plan))
    (away / "decks").mkdir()
    for name in ("batch", "disp-001"):
        shutil.copy(root / "here" / "sp" / "diamond_sp.d12", away / "decks" / f"{name}.d12")
        shutil.copy(root / "here" / "sp" / "diamond_sp.out", away / "decks" / f"{name}.out")
    (root / "here" / "batch_1").mkdir()
    (root / "here" / "batch_1" / "batch.json").write_text(json.dumps(
        {"calc": "SP", "parents": {"here/sp/diamond_sp.out": os.path.relpath(away / "decks" / "batch.d12", root)}}))
    for name, jobs in (("set_away", [str(away / "decks" / "disp-001")]), ("set_here", ["disp-001"])):
        d = root / "phonons" / name
        d.mkdir(parents=True)
        (d / "mace_phonopy.json").write_text(json.dumps({"parent_out": str(away / "decks" / "batch.out"), "jobs": jobs,
                                                         "dim": [[2, 0, 0], [0, 2, 0], [0, 0, 2]], "warnings": []}))
    d = root / "here" / "band" / "diamond_band.handoff"
    d.mkdir(exist_ok=True)
    (d / "handoff.json").write_text(json.dumps({"parent": {"path": str(away / "decks" / "batch.out"), "sha256": "0" * 64}}))


def hook(tmp: Path):
    """(the PYTHONPATH entry, the log)."""
    d, log = tmp / "hook", tmp / "reads.log"
    d.mkdir()
    (d / "sitecustomize.py").write_text(HOOK.format(away=AWAY, log=str(log), events=EVENTS))
    return d, log


class Reads:
    def __init__(self, log: Path):
        self.log, self.at = log, 0

    def new(self):
        """The lines since the last call: [(event, path, frames)]."""
        with open(self.log, "rb") as f:
            f.seek(self.at)
            data = f.read()
        data = data[:data.rfind(b"\n") + 1]
        self.at += len(data)
        return [tuple(ln.split("\t")) for ln in data.decode().splitlines()]
