"""The recording routes take a run's material from ``names_join.material_for`` (PLAN-NAMES §3.5; round 246 answer 3;
S-58, S-56's case clause; C2N-16, C2N-18, C3-880).

A run recorded under a name the database already has joins that material only when it is the same input file,
continues one of its runs, or is the same structure in any cell choice; otherwise it becomes its own material with its
folder added (``NiO_projB``) and one line says so. Every case goes through ``mace_cli`` as a subprocess in one working
folder whose ``./materials.db`` is read back with sqlite:

``run``     ``mace run --track`` (``local_run.Tracker.start``) with the stub CRYSTAL and pw.x of
            tests/test_mace_run_cli.py and tests/test_local_run_qe.py; the stub writes a real CRYSTAL output when the
            case gives one (``STUB_OUT``).
``submit``  ``mace submit --track`` (``EnhancedCrystalQueueManager._prepare_calculation``; another code's input:
            ``register_run``) on the fake SLURM; a run that ends with an output ends as a job does (its output
            appears, the job leaves the queue, its completion step records it). The database is read after ``mace
            submit`` returns and again after ``mace status``.

The decks are the example suite's: diamond's OPT deck and its output, the SP deck ``mace opt2d12`` wrote from that
output, the hBN slab's SP deck and output (layer group 78), the NiO deck MACE wrote (tests/data/handoff_structures),
and PQ-B's diamond SP input for Quantum ESPRESSO, copied under the names each case needs.

A symmetric slab, chain or molecule deck (a layer, rod or point group other than 1) cannot be read before it has run:
until the reader for them lands, such a deck that no lineage record, ``handoff.json`` or same path catches is
decided by test 5 and gets "could not be compared". The cases that pin that line are listed by name in
``UNTIL_THE_LOW_DIMENSIONAL_READER``: they are not a statement that the line is right, only of what is true today.
"""
import hashlib
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from queue_budget_helpers import complete, rows
from test_array_default_path_golden import _env as slurm_env
from test_local_run_qe import PW, UPF
from test_mace_run_cli import LOGGER, MPIRUN_STUB, SQUEUE, _exe
from test_mace_run_cli import pytestmark as crystal_stubs

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond"
HBN = SUITE / "3-slab-2d" / "hBN" / "SP"
NIO = REPO_ROOT / "tests" / "data" / "handoff_structures" / "nio_afm.d12"
QE_GOLDEN = REPO_ROOT / "tests" / "data" / "qe" / "golden_inputs" / "diamond_sp"
QE_RUN = SUITE / "qe" / "2-dense-3d" / "diamond" / "SP"

#: the cases decided by test 5 only because a symmetric low-dimensional deck cannot be read before it has run: when
#: the reader lands, each one's "could not be compared" becomes "is not the structure of" (the material it gets
#: stays the same)
UNTIL_THE_LOW_DIMENSIONAL_READER = []

ROUTES = [pytest.param("run", marks=crystal_stubs), "submit"]

# A CRYSTAL binary (tests/test_mace_run_cli.py's stub, cut down): it writes the real output $STUB_OUT names, else
# a short completed one, and a wavefunction.
CRYSTAL_STUB = r"""#!/bin/bash
name=$(basename "$0")
cat > /dev/null
if [ -n "$STUB_OUT" ]; then
  cat "$STUB_OUT"
else
  echo " EEEEEEEEEE STARTING  stub $name"
  echo " EEEEEEEEEE TERMINATION  DATE 02 10 2026"
  echo "    TOTAL CPU TIME =        1.000"
fi
case "$name" in *crystal) echo "fort9 of $PWD" > fort.9 ;; esac
"""


def put(src, dst):
    """A real file at ``dst`` (its ``.xz`` unpacked); the parent folders made."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copyfile(src, dst)
    else:
        dst.write_bytes(lzma.decompress(Path(str(src) + ".xz").read_bytes()))
    return dst


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Folder:
    """One working folder whose ``./materials.db`` a route records into."""

    def __init__(self, tmp, route):
        self.tmp, self.route = Path(tmp), route
        self.work = self.tmp / "work"
        self.work.mkdir()
        self.db = self.work / "materials.db"
        self.outputs = self.tmp / "outputs"
        self.outputs.mkdir()
        self.text = ""
        if route == "submit":
            self.fake = FakeSlurm(self.tmp / "fs")
            self.env = slurm_env(self.tmp, self.fake)
            self.env["MACE_SITE_CONFIG"] = "none"
            self.env["MACE_QUEUE_STATE_DIR"] = str(self.tmp / "queue_state")
            self.env["XDG_CACHE_HOME"] = str(self.tmp / "cache")
            self.env["MACE_QE_PSEUDO_ROOT"] = os.environ.get("MACE_QE_PSEUDO_ROOT", "")
        else:
            self.env = self._stubs()

    def _stubs(self):
        stubs = self.tmp / "stubs"
        stubs.mkdir()
        _exe(stubs / "mpirun", MPIRUN_STUB)
        _exe(stubs / "pw.x", PW)
        for name in ("python", "sbatch", "module"):
            _exe(stubs / name, LOGGER)
        _exe(stubs / "squeue", SQUEUE)
        ebroot = self.tmp / "ebroot"
        (ebroot / "bin").mkdir(parents=True)
        for name in ("Pcrystal", "Pproperties", "crystal", "properties"):
            _exe(ebroot / "bin" / name, CRYSTAL_STUB)
        for d in ("home", "xdg", "stubdir"):
            (self.tmp / d).mkdir()
        return {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(self.tmp / "home"), "SCRATCH": str(self.tmp / "scratch"),
                "EBROOTCRYSTAL": str(ebroot), "STUB_LOG": str(self.tmp / "stub.log"),
                "STUB_DIR": str(self.tmp / "stubdir"), "USER": "mace_no_such_user_zz",
                "XDG_RUNTIME_DIR": str(self.tmp / "xdg"), "MACE_NO_BANNER": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "LANG": "C.UTF-8", "MACE_SITE_CONFIG": "none", "MACE_HOME": str(REPO_ROOT),
                "PYTHONNOUSERSITE": "1"}

    def mace(self, *args, **env):
        r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(self.work),
                           env={**self.env, **env}, capture_output=True, text=True, timeout=600,
                           stdin=subprocess.DEVNULL)
        r.text = r.stdout + r.stderr
        self.text += r.text
        return r

    def record(self, inp, out=None):
        """Record ``inp`` (a path in the working folder) through the route; ``out``: the output its run ends with."""
        rel = Path(inp).relative_to(self.work)
        if self.route == "run":
            env = {}
            if out is not None:
                env["STUB_OUT" if rel.suffix == ".d12" else "STUB_PWO"] = str(out)
            elif rel.suffix == ".pwi":
                env["STUB_PWO"] = str(REPO_ROOT / "tests" / "data" / "qe" / "F03_diamond_pbe_scf"
                                      / "F03_diamond_pbe_scf.pwo")
            r = self.mace("run", "--track", "-n", "1", rel, **env)
            assert "Traceback" not in r.text, r.text[-4000:]
            return r
        r = self.mace("submit", "--track", rel)
        assert r.returncode == 0 and "Traceback" not in r.text, r.text[-4000:]
        if out is not None:
            row = next(c for c in rows(str(self.db)).values() if Path(c["input_file"]).resolve() == inp.resolve())
            p = complete(self.fake, self.env, self.db, row, out)
            assert p.returncode == 0 and "Traceback" not in p.stdout + p.stderr, (p.stdout + p.stderr)[-4000:]
        return r

    def ids(self, *inputs):
        """{input as given in the working folder: its material}, read from ./materials.db (after ``mace status`` too,
        on the submit route: C3-880 (c))."""
        got = self._ids(inputs)
        if self.route == "submit":
            st = self.mace("status")
            assert "Traceback" not in st.text, st.text[-3000:]
            assert self._ids(inputs) == got
        return got

    def _ids(self, inputs):
        with sqlite3.connect(str(self.db)) as conn:
            recorded = conn.execute("SELECT input_file, material_id FROM calculations").fetchall()
        by_path = {Path(i).resolve(): m for i, m in recorded if i}
        return {str(Path(i).relative_to(self.work)): by_path.get(Path(i).resolve()) for i in inputs}

    def metadata(self, material_id):
        with sqlite3.connect(str(self.db)) as conn:
            row = conn.execute("SELECT metadata_json FROM materials WHERE material_id = ?", (material_id,)).fetchone()
        assert row is not None, material_id
        return json.loads(row[0]) if row[0] else None

    def materials(self):
        with sqlite3.connect(str(self.db)) as conn:
            return sorted(r[0] for r in conn.execute("SELECT material_id FROM materials"))

    def notes(self):
        """The lines that name a material a run was recorded as (T-N6, T-N7), as printed."""
        return [ln for ln in self.text.splitlines() if "recorded as" in ln]


def structures():
    """A case whose answer needs two structures compared or a line that names their formulas: CRYSTAL's deck reader
    and the line's formula need ase, the comparison spglib (both in requirements.txt; two of the test interpreters
    lack ase)."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")


def prefix(route):
    return "mace run: " if route == "run" else ""


def diamond_run(f, folder="projA", name="NiO.d12"):
    """The suite's diamond OPT deck as ``folder/name`` and its output (to end the run with)."""
    return put(DIAMOND / "OPT" / "diamond_opt.d12", f.work / folder / name), \
        put(DIAMOND / "OPT" / "diamond_opt.out", f.outputs / "diamond_opt.out")


#: the keys ``extract_material_info_from_d12`` gives a CRYSTAL deck's material (a completed run's extraction adds
#: its own); the two this change adds, only to a material of more than one input or one split off a name (N2)
SINGLE = {"original_file", "file_size", "created_time", "detected_calc_type"}
ADDED = {"inputs", "split_from"}


def as_before(meta):
    """A single-name material's ``metadata_json``: the keys it held before, none of the two added."""
    return SINGLE <= set(meta) and not ADDED & set(meta)


# --- row 1: two decks of one name -----------------------------------------------------------------------------------

@pytest.mark.parametrize("route", ROUTES)
def test_two_structures_of_one_name_are_two_materials_and_one_line_says_so(tmp_path, route):
    """The hBN slab run first (its output read), then a diamond deck of the same file name from another folder: the
    diamond is not the hBN structure, so it becomes ``NiO_projB`` (T-N6, once). In place its files keep ``NiO``."""
    structures()
    f = Folder(tmp_path, route)
    hbn = put(HBN / "hBN_sp.d12", f.work / "projA" / "NiO.d12")
    f.record(hbn, put(HBN / "hBN_sp.out", f.outputs / "hBN_sp.out"))
    dia = put(DIAMOND / "OPT" / "diamond_opt.d12", f.work / "projB" / "NiO.d12")
    f.record(dia)
    assert f.ids(hbn, dia) == {"projA/NiO.d12": "NiO", "projB/NiO.d12": "NiO_projB"}
    line = (prefix(route) + "Note: projB/NiO.d12 is not the structure of the material NiO (BN, 2 atoms; here C, 8 "
            "atoms): recorded as NiO_projB; its files keep the name NiO")
    assert f.notes() == [line], f.text[-4000:]
    # row 3: the new material lists its input and the name it was split off; the first keeps what it held before
    meta = f.metadata("NiO_projB")
    assert SINGLE <= set(meta), meta
    assert (meta["inputs"], meta["split_from"]) == ([{"path": str(dia), "sha256": sha(dia)}], "NiO")
    assert as_before(f.metadata("NiO")), f.metadata("NiO")


@pytest.mark.parametrize("route", ROUTES)
def test_a_slab_deck_that_has_not_run_could_not_be_compared(tmp_path, route):
    """Diamond first, then the hBN slab deck under the same file name: before it has run, MACE cannot read a slab
    deck in layer group 78, so it could not be compared (T-N7) and is recorded apart. Listed in
    ``UNTIL_THE_LOW_DIMENSIONAL_READER``: with the reader the line is T-N6 and the material the same."""
    f = Folder(tmp_path, route)
    dia, out = diamond_run(f)
    f.record(dia, out)
    hbn = put(HBN / "hBN_sp.d12", f.work / "projB" / "NiO.d12")
    f.record(hbn)
    assert f.ids(dia, hbn) == {"projA/NiO.d12": "NiO", "projB/NiO.d12": "NiO_projB"}
    import importlib.util
    if importlib.util.find_spec("ase") is None:   # the slab deck is read with ASE: without it T-N7, as before LG
        assert f.notes() == [prefix(route) + "Note: projB/NiO.d12 could not be compared with the material NiO: "
                             "recorded as NiO_projB; its files keep the name NiO"], f.text[-4000:]
        return
    assert [n.split(" (")[0] + n[n.index("):") + 1:] for n in f.notes()] == [
        prefix(route) + "Note: projB/NiO.d12 is not the structure of the material NiO: recorded as NiO_projB; its files "
        "keep the name NiO"], f.text[-4000:]       # read since LG: T-N6, the material the same


@pytest.mark.parametrize("route", ROUTES)
def test_the_same_deck_from_two_folders_is_one_material_with_no_line(tmp_path, route):
    f = Folder(tmp_path, route)
    a, _out = diamond_run(f)
    f.record(a)
    b = put(a, f.work / "projB" / "NiO.d12")
    f.record(b)
    assert f.ids(a, b) == {"projA/NiO.d12": "NiO", "projB/NiO.d12": "NiO"}
    assert f.notes() == [] and f.materials() == ["NiO"], f.text[-4000:]
    # row 3: a second path joined by its bytes is listed with the material's inputs, the first one first (as the
    # material's source_file spells it: mace submit stores the path as typed, relative to the database's folder)
    meta = f.metadata("NiO")
    assert SINGLE <= set(meta) and "split_from" not in meta, meta
    assert [((f.work / e["path"]).resolve(), e["sha256"]) for e in meta["inputs"]] == [(a.resolve(), sha(a)),
                                                                                        (b.resolve(), sha(b))]


@pytest.mark.parametrize("route", ROUTES)
def test_a_deck_written_from_the_first_run_s_output_joins_it_from_a_third_folder(tmp_path, route):
    """The SP deck ``mace opt2d12`` wrote from the diamond OPT's output (the suite's), in a third folder: it continues
    the run (test 3), so it joins with no line and adds no key."""
    structures()
    f = Folder(tmp_path, route)
    dia, out = diamond_run(f)
    f.record(dia, out)
    sp = put(DIAMOND / "SP" / "diamond_sp.d12", f.work / "projC" / "NiO_sp.d12")
    f.record(sp)
    assert f.ids(dia, sp) == {"projA/NiO.d12": "NiO", "projC/NiO_sp.d12": "NiO"}
    assert f.notes() == [] and f.materials() == ["NiO"], f.text[-4000:]
    assert as_before(f.metadata("NiO")), f.metadata("NiO")


@pytest.mark.parametrize("route", ROUTES)
def test_a_cross_code_deck_joins_its_parent_s_material_by_its_handoff_record(tmp_path, route):
    """A CRYSTAL deck written from a Quantum ESPRESSO run carries ``<stem>.handoff/handoff.json``: it is recorded under
    its parent's material (test 1), whatever its own file name says."""
    f = Folder(tmp_path, route)
    pwi = put(QE_RUN / "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwi", f.work / "qe" / "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwi")
    pwo = put(QE_RUN / "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo", f.work / "qe" / "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo")
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(f.db))
    db.create_material("diamond", "C", source_file=str(pwi))
    calc = db.create_calculation("diamond", "SP", input_file=str(pwi))
    db.update_calculation_status(calc, "completed", output_file=str(pwo))
    deck = put(DIAMOND / "SP" / "diamond_sp.d12", f.work / "next" / "NiO.d12")
    record = f.work / "next" / "NiO.handoff" / "handoff.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"parent": {"path": "../qe/%s" % pwo.name, "sha256": sha(pwo), "calc_id": calc},
                                  "geometry_source_calc_id": calc}))
    f.record(deck)
    assert f.ids(deck) == {"next/NiO.d12": "diamond"}
    assert f.notes() == [] and f.materials() == ["diamond"], f.text[-4000:]


@pytest.mark.parametrize("route", ROUTES)
def test_names_that_differ_only_in_case_are_one_name(tmp_path, route):
    """S-56's case clause: ``nio.d12`` beside a material ``NiO`` is the same name: another structure gets its folder
    added (``nio_projB``, T-N6), the same deck joins ``NiO``."""
    structures()
    f = Folder(tmp_path, route)
    dia, _out = diamond_run(f)
    f.record(dia)
    other = put(NIO, f.work / "projB" / "nio.d12")
    f.record(other)
    same = put(dia, f.work / "projC" / "nio.d12")
    f.record(same)
    assert f.ids(dia, other, same) == {"projA/NiO.d12": "NiO", "projB/nio.d12": "nio_projB", "projC/nio.d12": "NiO"}
    assert f.notes() == [prefix(route) + "Note: projB/nio.d12 is not the structure of the material NiO (C, 8 atoms; "
                         "here NiO, 12 atoms): recorded as nio_projB; its files keep the name nio"], f.text[-4000:]


# --- row 2: another code's route, and the three routes on one tree ------------------------------------------------

def qe_input(f, folder, scale=None):
    """PQ-B's diamond SP input as ``folder/NiO.pwi``, its run record naming the material ``NiO`` and the stub
    pseudopotential (recorded with its sha256); ``scale``: the cell scaled by it (another structure)."""
    d = f.work / folder
    (d / "pseudo").mkdir(parents=True)
    text = (QE_GOLDEN / "job.pwi").read_text()
    if scale is not None:
        text = text.replace("1.7834", "%.4f" % (1.7834 * scale))
    (d / "NiO.pwi").write_text(text)
    (d / "pseudo" / "C_std.upf").write_text(UPF)
    record = json.loads((QE_GOLDEN / "job.mace.json").read_text())
    record["material_id"] = "NiO"
    record["run"]["pseudo"]["files"]["C"]["sha256"] = sha(d / "pseudo" / "C_std.upf")     # the stub's, as staged
    (d / "NiO.mace.json").write_text(json.dumps(record))
    return d / "NiO.pwi"


@pytest.mark.parametrize("route", ROUTES)
def test_two_quantum_espresso_inputs_whose_records_name_one_material(tmp_path, route):
    """Another code's material is its run record's (``code_run_row``): two inputs whose records both name ``NiO``,
    the second with its cell 1 % larger, are two materials with one line."""
    structures()
    f = Folder(tmp_path, route)
    a = qe_input(f, "projA")
    f.record(a)
    b = qe_input(f, "projB", scale=1.01)
    f.record(b)
    assert f.ids(a, b) == {"projA/NiO.pwi": "NiO", "projB/NiO.pwi": "NiO_projB"}
    assert f.notes() == [prefix(route) + "Note: projB/NiO.pwi is not the structure of the material NiO (C, 2 atoms, "
                         "cell 2.522 × 2.522 × 2.522 Å; here cell 2.547 × 2.547 × 2.547 Å): "
                         "recorded as NiO_projB; its files keep the name NiO"], f.text[-4000:]
    assert f.metadata("NiO_projB")["split_from"] == "NiO"


#: one tree, its ids: the same on every route
TREE = {
    "crystal": {"projA/NiO.d12": "NiO", "projB/NiO.d12": "NiO_projB", "projC/NiO_sp.d12": "NiO",
                "projD/NiO.d12": "NiO", "projE/nio.d12": "nio_projE"},
    "qe": {"projA/NiO.pwi": "NiO", "projB/NiO.pwi": "NiO_projB", "projC/NiO.pwi": "NiO"},
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("code", sorted(TREE))
def test_the_routes_give_the_same_ids_for_the_same_tree(tmp_path, route, code):
    structures()
    f = Folder(tmp_path, route)
    if code == "crystal":
        dia, out = diamond_run(f)
        f.record(dia, out)
        inputs = [dia, put(HBN / "hBN_sp.d12", f.work / "projB" / "NiO.d12"),
                  put(DIAMOND / "SP" / "diamond_sp.d12", f.work / "projC" / "NiO_sp.d12"),
                  put(dia, f.work / "projD" / "NiO.d12"), put(NIO, f.work / "projE" / "nio.d12")]
    else:
        inputs = [qe_input(f, "projA"), qe_input(f, "projB", scale=1.01), qe_input(f, "projC")]
        f.record(inputs[0])
    for inp in inputs[1:]:
        f.record(inp)
    assert f.ids(*inputs) == TREE[code]
