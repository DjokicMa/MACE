"""PL-E2E: LAMMPS end to end (contracts/LAMMPS.md, the test row "CIF -> mace_cli convert --code lammps --calc-type MD
(subprocess) -> submit (fake SLURM replaying H5) -> callback -> rows, blob, files -> GUI endpoint equal; SP and OPT
paths; refusals exit 2 with their reasons"; phases/PL.md, PL-E2E). This file: MD on a molecule, a chain, a layer and
a bulk crystal, an MD run from golden inputs, a run stopped by the time limit, and the refusals of ``mace convert``;
``tests/test_lammps_e2e_paths.py`` runs the single-point and minimization chains through the same helpers.

The chain, every step as a user runs it:
1. a P1 CIF of PL-B's structure (``tests/test_codes_lammps_write.py`` ``STRUCTURES``, ASE's writer) converted by
   ``mace_cli convert --code lammps --batch`` (no prompt typed, the MD seed typed as PL-B's 777);
2. ``mace_cli submit --track <name>.lmp`` with the fake SLURM of ``tests/fake_slurm.py`` first on ``PATH`` (the
   fake ``sbatch`` asserted first, no ``SLURM_*`` variable in the child);
3. the job leaves the queue and its outputs are replayed: the PL-HP1 row's files (``tests/data/lammps/MANIFEST.json``,
   assembled by PL-C's rule, ``tests/test_codes_lammps_read.py`` ``assemble``) put in the run folder under the
   run's name (``job.log`` -> ``<name>.log``, ``job_final.data`` -> ``<name>_final.data``), gunzipped by the test;
4. ``manager.py --callback-mode completion`` as the job script's last line runs it, with the fake ``sacct``;
5. the ``calculations`` row, its properties, the ``md_thermo_series`` blob and the ``files`` rows, read from
   ``materials.db`` (the DB is the complete record), and the GUI's Properties payload
   (``properties_routes.run_view``) on ``<name>.log``.

The replay stands for a real run only when the CLI wrote the input the PL-HP1 row ran (PL-B's golden of the same
structure): ``same_lammps_input`` checks it per case. ``<name>.lmp`` is the golden ``job.lmp`` with the run name
put in; the data file is the golden's line for line except the atom coordinates and the box bounds of the
non-periodic axes; the coordinates are equal within 1e-5 Å (the precision of the P1 CIF the CLI reads) modulo the
periodic box vectors, after one shift common to all atoms along the non-periodic axes, by which the box bounds of
those axes move too (the P1 CIF centers a molecule, chain or layer in its vacuum box, ``to_ase(vacuum=15.0)``, so
LAMMPS gets the same system translated; diamond's P1 CIF puts some atoms in other periodic images); every other
field of the sidecar's ``lammps`` object is equal (types, type map, supercell, multiplicity, styles, seed). The
sidecar's ``rotation`` and ``wrap`` (how the CIF's frame and images map onto LAMMPS's) are the CIF's own.

V2: every expected number cites the fixture line LAMMPS printed or a hand calculation; every other stored value
is compared with ``extract``/``thermo_series`` of the same run (differential); refusal and recovery texts are read
from the code at run time; file checksums are ``hashlib.sha256`` of the files on disk.
"""
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import statistics
import time
from datetime import datetime
from pathlib import Path

import pytest

from array_helpers import callback, rows
from fake_slurm import FakeSlurm
from helpers import REPO_ROOT
from test_cli_code_qe import child_env, flags_for, mace, p1_cif, sidecar_of, written

from mace import codes

DATA = REPO_ROOT / "tests" / "data" / "lammps"
GOLDEN = DATA / "golden_inputs"
FF = "UFF4MOF"                      # PL-B's force field for every golden (tests/test_codes_lammps_write.py CASES)
DIMS = {"EC": 0, "polyacetylene": 1, "hBN": 2, "diamond": 3, "SOD": 3}
SEED = 777                          # PL-B's golden MD seed (golden_inputs/*-md/job.mace.json "md.seed")
POS_TOL = 1e-5                      # Å: the P1 CIF's coordinates (ASE's CIF writer) as the CLI reads them back
INPUTS = ("job.lmp", "job.data", "job.mace.json")
TIMEOUT = 300
ASE_REASON = "mace convert reads CIF files with ASE"
#: LAMMPS's banner on line 1 of every PL-HP1 log ("LAMMPS (2 Aug 2023 - Update 2)", e.g. h2-diamond-sp/job.log:1),
#: as PV-A's version form (mace/codes/lammps/backend.py version_key)
VERSION = "2Aug2023_update2"


def _ase():
    return pytest.importorskip("ase", reason=ASE_REASON)


def _text(path: Path) -> str:
    data = path.read_bytes()
    return (gzip.decompress(data) if path.name.endswith(".gz") else data).decode("utf-8")


def _golden_file(gid: str, name: str) -> Path:
    p = GOLDEN / gid / name
    return p if p.exists() else GOLDEN / gid / (name + ".gz")


def _named(text: str, name: str) -> str:
    """A golden text with its run name ``job`` replaced by ``name`` (``job.data``, ``job_final.data``, the title)."""
    return re.sub(r"\bjob(?![A-Za-z0-9])", name, text)


# --- the CLI's input against the row's golden input -----------------------------------------------------------------

_BOX = {"xlo xhi": 0, "ylo yhi": 1, "zlo zhi": 2}


def _data_parts(text: str):
    """(the lines outside the Atoms rows and the box bounds, {axis: (lo, hi)}, the tilts, the Atoms rows)."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Atoms")) + 2
    end = next(i for i in range(start, len(lines)) if not lines[i].strip())
    bounds, tilt, other = {}, (0.0, 0.0, 0.0), []
    for i, line in enumerate(lines):
        tail = " ".join(line.split()[2:])
        if start <= i < end:
            continue
        if tail in _BOX:
            bounds[_BOX[tail]] = tuple(float(x) for x in line.split()[:2])
        elif tail == "xy xz yz":
            tilt = tuple(float(x) for x in line.split()[:3])
            other.append(line)
        else:
            other.append(line)
    return other, bounds, tilt, [lines[i].split() for i in range(start, end)]


def _close(a, b) -> bool:
    """Equal, floats within ``POS_TOL`` (the sidecar's lengths come from the CIF's coordinates)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= POS_TOL
    return a == b


#: the writer's first line names the MACE version that wrote it (``codes/lammps/write.py``), which the goldens hold as
#: the release they were made with: compared with the version left out, as tests/test_codes_lammps_write.py does
_VERSION_LINE = re.compile(r"^# MACE \S+ LAMMPS", re.M)


def _unversioned(text: str) -> str:
    return _VERSION_LINE.sub("# MACE <version> LAMMPS", text)


def same_lammps_input(work: Path, name: str, gid: str, record: dict) -> None:
    """The CLI's ``<name>.lmp``/``.data``/``.mace.json`` are the system golden ``gid`` ran (module docstring), up to
    the version on the first line."""
    golden_lmp = _unversioned(_named(_text(_golden_file(gid, "job.lmp")), name))
    lmp = _unversioned((work / (name + ".lmp")).read_text(encoding="utf-8"))
    assert lmp == golden_lmp, gid
    boundary = next(line.split()[1:] for line in lmp.splitlines() if line.startswith("boundary"))
    periodic = [b == "p" for b in boundary]
    mine, bounds, tilt, atoms = _data_parts(_unversioned((work / (name + ".data")).read_text(encoding="utf-8")))
    theirs, gbounds, gtilt, gatoms = _data_parts(_unversioned(_named(_text(_golden_file(gid, "job.data")), name)))
    assert mine == theirs and tilt == gtilt and len(atoms) == len(gatoms), gid
    shift = [0.0 if periodic[k] else bounds[k][0] - gbounds[k][0] for k in range(3)]
    for k in range(3):
        if periodic[k]:
            assert bounds[k] == gbounds[k], (gid, k)
        else:
            assert abs(bounds[k][1] - gbounds[k][1] - shift[k]) <= POS_TOL, (gid, k)
    lx, ly, lz = (bounds[k][1] - bounds[k][0] for k in range(3))
    xy, xz, yz = tilt
    vectors = ((lx, 0.0, 0.0), (xy, ly, 0.0), (xz, yz, lz))
    for mine_row, gold_row in zip(atoms, gatoms):
        assert mine_row[:4] == gold_row[:4] and mine_row[7:] == gold_row[7:], (gid, mine_row, gold_row)
        r = [float(mine_row[4 + k]) - float(gold_row[4 + k]) - shift[k] for k in range(3)]
        # r = n1 a + n2 b + n3 c (the box's lower-triangular vectors), solved from z up
        n3 = r[2] / lz
        n2 = (r[1] - n3 * yz) / ly
        n1 = (r[0] - n2 * xy - n3 * xz) / lx
        whole = [round(n) for n in (n1, n2, n3)]
        assert all(w == 0 for w, p in zip(whole, periodic) if not p), (gid, mine_row)
        rest = [r[i] - sum(w * v[i] for w, v in zip(whole, vectors)) for i in range(3)]
        assert max(abs(x) for x in rest) <= POS_TOL, (gid, mine_row, gold_row, rest)
    golden = json.loads(_golden_file(gid, "job.mace.json").read_text(encoding="utf-8"))
    assert record["material_id"] == golden["material_id"] and record["periodicity"] == golden["periodicity"]
    own = {k: v for k, v in record["lammps"].items() if k not in ("rotation", "wrap", "box")}
    assert _close(own, {k: v for k, v in golden["lammps"].items() if k not in ("rotation", "wrap", "box")}), gid
    box, gbox = record["lammps"]["box"], golden["lammps"]["box"]
    for key in ("xy", "xz", "yz"):
        assert abs(box.get(key, 0.0) - gbox.get(key, 0.0)) <= POS_TOL
    for k, (lo, hi) in enumerate((("xlo", "xhi"), ("ylo", "yhi"), ("zlo", "zhi"))):
        for end in (lo, hi):
            assert abs(box[end] - gbox[end] - shift[k]) <= POS_TOL, (gid, end)


# --- the chain ------------------------------------------------------------------------------------------------------

class Chain:
    """One run through the chain: the folder, the run name, the fake SLURM, the child env, the row."""

    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        self.work = tmp_path / "run"
        self.work.mkdir()
        self.env = child_env(tmp_path)
        self.fake = FakeSlurm(tmp_path / "fs")
        self.env.update({k: v for k, v in self.fake.env.items() if k == "PATH" or k.startswith("FAKE_SLURM_")})
        self.name = None
        self.texts = []

    @property
    def out(self) -> Path:
        return self.work / (self.name + ".log")

    @property
    def db(self) -> Path:
        return self.work / "materials.db"

    @property
    def sidecar(self) -> dict:
        return json.loads((self.work / (self.name + ".mace.json")).read_text(encoding="utf-8"))

    def run(self, *args):
        proc = mace(self.env, *args, cwd=self.work)
        self.texts.append(proc.stdout + proc.stderr)
        return proc

    # 1. the input
    def convert(self, sid: str, kind: str, gid: str, values=None) -> "Chain":
        _ase()
        import test_codes_lammps_write as plb
        values = dict(values or {})
        if kind == "MD":
            values["md.seed"] = SEED            # the child draws its own seed unless one is typed
        cif = p1_cif(plb.STRUCTURES[sid](), self.work / ("%s.cif" % sid))
        proc = self.run("convert", "--code", "lammps", "--batch", "--calc-type", kind, "--method-forcefield", FF,
                        "--dimensionality", str(DIMS[sid]), cif.name, *flags_for("lammps", kind, values, "forcefield"))
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
        side, record = sidecar_of(self.work)
        self.name = side.name[:-len(".mace.json")]
        same_lammps_input(self.work, self.name, gid, record)
        return self

    def golden_inputs(self, gid: str, name: str) -> "Chain":
        """Golden ``gid``'s inputs under the run name ``name`` (the CLI's name substitution, nothing else)."""
        self.name = name
        for f in INPUTS:
            text = _text(_golden_file(gid, f))
            (self.work / (name + f[len("job"):])).write_text(text if f == "job.mace.json" else _named(text, name),
                                                             encoding="utf-8")
        return self

    # 2. the submission
    def submit(self) -> "Chain":
        sbatch = shutil.which("sbatch", path=self.env["PATH"])
        assert sbatch is not None and Path(sbatch) == self.fake.bindir / "sbatch", sbatch
        assert not [k for k in self.env if k.startswith("SLURM_")]
        proc = self.run("submit", "--track", self.name + ".lmp")
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        (sb,) = self.fake.calls("sbatch")
        assert sb["argv"][-1] == self.name + ".sh" and Path(sb["cwd"]).resolve() == self.work.resolve()
        assert sb["env"] == {}                      # no SLURM_* variable reached sbatch
        (record,) = self.fake.records()
        self.job_id = str(record["id"])
        (row,) = rows(self.db).values()
        self.calc_id = row["calc_id"]
        assert (row["status"], row["code"], row["slurm_job_id"]) == ("submitted", "lammps", self.job_id)
        assert row["material_id"] == self.sidecar["material_id"]
        return self

    # 3. the job's outputs
    def replay(self, rid: str) -> "Chain":
        from test_codes_lammps_read import ROWS, assemble
        staged = assemble(rid, self.root / "replay").parent
        when = time.time() + 2                      # after the row's submission (_code_output's rule)
        for f in ROWS[rid]["files"]:
            fname = f["name"][:-3] if f["name"].endswith(".gz") else f["name"]
            if fname in INPUTS:
                continue
            dest = self.work / (self.name + fname[len("job"):])
            shutil.copyfile(staged / fname, dest)
            os.utime(dest, (when, when))
        self.fake.remove_record(self.job_id)        # the job left the queue
        return self

    # 4. the completion callback
    def callback(self, state: str = "COMPLETED") -> str:
        end = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        self.fake.update(sacct={self.job_id: [[self.job_id, state, end]]})
        cb = callback(self.env, self.work, self.db, mode="completion", extra_env={"MACE_DB_PATH": str(self.db)},
                      timeout=TIMEOUT)
        text = cb.stdout + cb.stderr
        self.texts.append(text)
        assert cb.returncode == 0, text[-6000:]
        self.callback_text = text
        return text

    @property
    def row(self) -> dict:
        return rows(self.db)[self.calc_id]


def stored_rows(db: Path, calc_id: str):
    """[(name, value, text, unit, category, blob?)] of the run's properties and property_blobs rows."""
    with sqlite3.connect(str(db)) as conn:
        got = [r + (False,) for r in conn.execute(
            "SELECT property_name, property_value, property_value_text, property_unit, property_category "
            "FROM properties WHERE calc_id = ?", (calc_id,))]
        got += [(r[0], None) + r[1:] + (True,) for r in conn.execute(
            "SELECT property_name, property_value_text, property_unit, property_category FROM property_blobs "
            "WHERE calc_id = ?", (calc_id,))]
    return got


def file_rows(db: Path, calc_id: str):
    with sqlite3.connect(str(db)) as conn:
        return [dict(zip(("file_type", "file_name", "file_path", "checksum"), r)) for r in conn.execute(
            "SELECT file_type, file_name, file_path, checksum FROM files WHERE calc_id = ?", (calc_id,))]


def _rel(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b))


def check_completed(c: Chain, kind: str) -> dict:
    """A-F of the brief (§1.4) on a completed run; returns {name: decoded value} of the stored rows."""
    from mace.codes.lammps.read import thermo_series
    from mace.core.identity import canonical_json
    from mace.core.run import RunHandle
    from mace.properties import registry
    backend = codes.get("lammps")
    text = c.callback_text
    side = c.sidecar
    row = c.row
    assert "Traceback" not in "".join(c.texts), "".join(c.texts)[-6000:]
    # A: the row
    assert (row["status"], row["code"], row["error_type"]) == ("completed", "lammps", None), text[-4000:]
    assert row["code_version"] == backend.detect_version(c.out.read_text(encoding="utf-8")) == VERSION
    assert row["material_id"] == side["material_id"] and row["slurm_job_id"] == c.job_id
    assert row["output_file"] == str(c.out) and row["method_json"] == side["run"]["method_json"]
    # B: the stored names are the extractor's non-None keys of the same run, and the callback's count
    want = {k: v for k, v in backend.extract(c.out, row["material_id"], c.calc_id).items() if v is not None}
    got = stored_rows(c.db, c.calc_id)
    names = [g[0] for g in got]
    assert sorted(names) == sorted(want) and len(names) == len(set(names)), sorted(set(names) ^ set(want))
    line = next(l for l in text.splitlines() if c.calc_id in l and "completed;" in l)
    m = re.search(r"stored (\d+) properties(?: and ([^;]+))?", line)
    assert m and int(m.group(1)) == len(names), line
    reported = [s.strip() for s in (m.group(2) or "").split(",") if s.strip()]
    values = {g[0]: registry.decode(g[1], g[2], g[0]) for g in got}
    # C: the MD thermo series, once, as the reader gives it
    blobs = [g for g in got if g[0] == "md_thermo_series"]
    if kind == "MD":
        (blob,) = blobs
        assert blob[5] is True
        series = thermo_series(RunHandle(material_id=row["material_id"], code="lammps", work_dir=str(c.work),
                                         job_name=c.name))
        assert json.loads(blob[2]) == json.loads(canonical_json(series.to_dict()))
    else:
        assert blobs == []
    # D: the files rows: every existing file of the run once, the trajectory with its checksum
    files = file_rows(c.db, c.calc_id)
    paths = [f["file_path"] for f in files]
    assert len(paths) == len(set(paths)), paths
    own = sorted(p for p in c.work.iterdir() if p.is_file() and (
        p.name.startswith(c.name + ".") or p.name in (c.name + "_final.data", c.name + "_final.lammpstrj",
                                                      c.name + "_traj.extxyz")))
    assert sorted(Path(p) for p in paths) == own, sorted(set(map(str, own)) ^ set(paths))
    for f in files:
        if f["checksum"] is not None:
            assert f["checksum"] == hashlib.sha256(Path(f["file_path"]).read_bytes()).hexdigest(), f
    types = {f["file_name"]: f["file_type"] for f in files}
    assert types[c.name + ".lmp"] == types[c.name + ".data"] == types[c.name + ".mace.json"] == "input"
    assert types[c.name + ".log"] == "output"
    final_names = [p.name for p in own if p.name in (c.name + "_traj.extxyz", c.name + ".final.extxyz",
                                                     c.name + ".final.cif")]
    assert sorted(reported) == sorted(final_names), (reported, final_names)
    for n in final_names:
        assert types[n] == "property", n
    if kind == "MD":
        assert c.name + "_traj.extxyz" in final_names
        traj = next(f for f in files if f["file_name"] == c.name + ".lammpstrj")
        assert traj["file_type"] == "trajectory" and traj["checksum"]
    # E: the GUI's Properties payload on <name>.log
    from mace.gui import properties_routes as PR
    from test_property_parity import St
    view = PR.run_view(St(c.work), c.out)
    assert (view["state"], view["code"]) == ("db", "lammps"), view.get("state")
    assert view["views"] == registry.views_for(backend.capabilities.property_kinds)
    assert view["calc"]["calc_id"] == c.calc_id
    info = view["run_info"]
    assert (info["code"], info["version"]) == ("lammps", row["code_version"])
    assert info["method"] == json.loads(side["run"]["method_json"])["name"] == FF
    assert sorted(r["name"] for r in view["rows"]) == sorted(names)
    by_name = {g[0]: g for g in got}
    for r in view["rows"]:
        name, value, text_, unit, category, blob = by_name[r["name"]]
        assert r["calc_id"] == c.calc_id and r["blob"] is blob
        if r["json"] and r.get("size", 0) > PR.INLINE_JSON:
            assert r["value"] is None and r["size"] == len(text_)
        else:
            assert r["value"] == values[name], name
        if unit:
            assert r["unit"] == unit, name
        if category:
            assert r["category"] == category, name
    # F: one sbatch (the submission), CRYSTAL's handler never ran
    assert len(c.fake.calls("sbatch")) == 1
    assert "Handling completed calculation" not in text
    return values


# --- 1. MD on four dimensionalities ---------------------------------------------------------------------------------

@pytest.mark.parametrize("sid", ["EC", "polyacetylene", "hBN", "diamond"])
def test_md_chain(sid, tmp_path):
    rid, gid = "h5-%s-md" % sid, "%s-md" % sid
    c = Chain(tmp_path).convert(sid, "MD", gid).submit().replay(rid)
    c.callback("COMPLETED")
    values = check_completed(c, "MD")
    md = {k for k in values if k.startswith("md_")}
    # LC4: the pressure, volume and density only for a 3D structure; the 2D in-plane stress is not an MD key
    three_d = {"md_mean_pressure_gpa", "md_mean_volume_a3", "md_mean_density_g_cm3"}
    assert (three_d <= md) is (DIMS[sid] == 3) and (three_d & md == set()) is (DIMS[sid] != 3)
    assert "ff_pressure_gpa" not in values or DIMS[sid] == 3
    if sid == "diamond":
        # h5-diamond-md/job.log.gz :81-91 (gunzipped), 11 thermo rows; temp (K) and pe (eV) as printed:
        temp = [298.15, 237.529436426106, 281.88275257332, 285.422127841756, 283.336015602783, 306.212548464162,
                321.501205304031, 299.035201531728, 284.769799638328, 298.089093087352, 305.883327482898]
        pe = [58.2194295757589, 66.1155273994153, 67.267162852055, 67.4953698379335, 66.9755814440027,
              68.0633365456248, 68.1994556308885, 68.4510317747513, 68.673664159999, 67.4868794089315,
              67.8802098607522]
        # nb = 11 // 5 = 2 batches < 4: no equilibration cut, every row kept
        assert _rel(values["md_mean_temperature_k"], 291.073773450224)             # mean(temp)
        assert _rel(values["md_mean_temperature_k"], statistics.fmean(temp))
        assert _rel(values["md_std_temperature_k"], 20.4939703110266)              # pstdev(temp)
        assert _rel(values["md_std_temperature_k"], statistics.pstdev(temp))
        # mean pe / (125 copies * 2 atoms): 0.267210053996405 eV per atom
        assert _rel(values["md_mean_potential_energy_ev_per_atom"], statistics.fmean(pe) / 250)
        assert _rel(values["md_mean_potential_energy_ev_per_atom"], 0.267210053996405)
        # etotal at :91 minus etotal at :81, per atom: (77.7648406766327 - 67.8541576336964) / 250
        assert _rel(values["md_etotal_drift_ev_per_atom"], 0.0396427321717452)
        assert values["md_frames_count"] == 11 and values["md_equilibration_found"] is False


# --- 2. MD from golden inputs (no ASE) ------------------------------------------------------------------------------

def _probe_env(c, tmp_path):
    """The scheduler probe's env, isolated as tests/test_qe_e2e.py's (``assert_auto_is_the_fake_slurm``): the local
    queue opted in, a host name that is no login node, no SLURM config file (so a cluster node's /etc/slurm/slurm.conf
    does not count) and PATH the fake's tools and this Python's folder only (another scheduler's tools do not count)."""
    import sys
    env = dict(c.env, PYTHONPATH=str(REPO_ROOT), MACE_LOCAL_QUEUE_DIR=str(tmp_path / "q"),
               MACE_HOSTNAME="ws1.example.org", MACE_SLURM_CONF_PATHS=str(tmp_path / "no-slurm.conf"),
               PATH=os.pathsep.join((str(c.fake.bindir), str(Path(sys.executable).parent))))
    env.pop("SLURM_CONF", None)
    return env


def test_md_chain_from_golden_inputs(tmp_path):
    """Golden EC-md under the run name ``EC_md`` (the CLI's name substitution) -> h5-EC-md: the chain without ASE.
    Also the scheduler ``auto`` gives with the fake first on ``PATH`` and the local queue opted in."""
    c = Chain(tmp_path).golden_inputs("EC-md", "EC_md")
    import subprocess
    import sys
    probe = subprocess.run([sys.executable, "-c", "from mace.submission import scheduler; "
                            "print(scheduler.for_site().name)"], cwd=str(c.work), capture_output=True, text=True,
                           env=_probe_env(c, tmp_path), timeout=TIMEOUT)
    assert probe.returncode == 0 and probe.stdout.split() == ["slurm"], probe.stdout + probe.stderr
    c.submit().replay("h5-EC-md")
    c.callback("COMPLETED")
    values = check_completed(c, "MD")
    assert "md_mean_pressure_gpa" not in values and "ff_pressure_gpa" not in values     # 0D (LC4)


# --- 3. the time-limit kill ------------------------------------------------------------------------------------------

def test_time_limit_kill_is_recorded_and_md_is_not_retried(tmp_path):
    """H9 (h9-SOD-md-200k-kill20: a 200k-step SOD MD killed at its time limit, its own job.lmp and sidecar, golden
    SOD-md's job.data as PL-C assembled it): sacct TIMEOUT -> failed, WALLTIME_HARD, nothing stored, no second sbatch,
    QL-J's walltime text."""
    from test_codes_lammps_read import ROWS, assemble
    from mace.codes.lammps.recovery import WALLTIME_STOP
    c = Chain(tmp_path)
    staged = assemble("h9-SOD-md-200k-kill20", tmp_path / "inputs").parent
    c.name = "job"
    shutil.copyfile(staged / "job.lmp", c.work / "job.lmp")
    shutil.copyfile(staged / "job.mace.json", c.work / "job.mace.json")
    (c.work / "job.data").write_text(_text(_golden_file("SOD-md", "job.data")), encoding="utf-8")
    assert "variant:" in ROWS["h9-SOD-md-200k-kill20"]["golden"]
    c.submit().replay("h9-SOD-md-200k-kill20")
    text = c.callback("TIMEOUT")
    row = c.row
    assert (row["status"], row["error_type"]) == ("failed", "WALLTIME_HARD"), text[-4000:]
    assert row["code"] == "lammps" and row["slurm_job_id"] == c.job_id
    assert stored_rows(c.db, c.calc_id) == []
    assert len(c.fake.calls("sbatch")) == 1 and WALLTIME_STOP in text, text[-4000:]
    assert "Traceback" not in "".join(c.texts) and "Handling completed calculation" not in text
    # the failed row keeps its records: the run's files and the version its log prints (job.log:1)
    assert row["code_version"] == VERSION
    assert {f["file_name"] for f in file_rows(c.db, c.calc_id)} >= {"job.lmp", "job.data", "job.log"}


# --- 4. the refusals of mace convert ----------------------------------------------------------------------------------

def _refused(tmp_path, structure_name, cif_of, kind, values, dimensionality):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    cif = cif_of(work / ("%s.cif" % structure_name))
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", kind,
                "--method-forcefield", FF, "--dimensionality", str(dimensionality), cif.name,
                *flags_for("lammps", kind, values, "forcefield"), cwd=work)     # a triple flag takes words: CIF first
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert written(work) == [] and "Traceback" not in proc.stderr
    return proc.stderr


@pytest.mark.parametrize("case", ["RT1", "RS2", "RS3"])
def test_convert_refusals(case, tmp_path):
    """Exit 2 with the reason (LK38), nothing written. RS3 in place of RL5: the ensemble is an interactive question
    only (no --md-ensemble flag) and ensembles beyond NVT are 1.2.0, so no batch convert can ask for NVE."""
    import test_codes_lammps_write as plb
    from mace.codes.lammps import capabilities as caps
    if case == "RT1":
        def cif_of(path):
            _ase()
            atoms = plb.diamond().to_ase()
            atoms.pbc = True
            atoms.set_chemical_symbols(["Rf"] * len(atoms))       # both atoms of the primitive cell
            from ase.io import write
            write(str(path), atoms, format="cif")
            return path
        err = _refused(tmp_path, "diamond", cif_of, "SP", {}, 3)
        for n in (1, 2):
            assert caps.rt1(FF, n, "Rf") in err, err
    elif case == "RS2":
        err = _refused(tmp_path, "hBN", lambda p: p1_cif(plb.hbn(), p), "SP", {"lammps.supercell": [5, 5, 2]}, 2)
        assert caps.rs2(2) in err, err
    else:
        err = _refused(tmp_path, "diamond", lambda p: p1_cif(plb.diamond(), p), "SP",
                       {"lammps.vdw_cutoff": 12.5, "lammps.vdw_switch_width": 12.5}, 3)
        assert caps.rs3(12.5, 12.5) in err, err
