"""The formula a CRYSTAL deck's material is registered with, on every route that registers one, with ase and without.

Routes: ``registration_info`` (the queue, ``mace run --track``, ``mace submit --track`` and a workflow's launch),
``extract_material_info_from_files`` with the deck alone (the queue's completion update) and the fresh-database
tool (``mace/database/utils/create_fresh_database.py``). "Right" is what ``material_info`` reads with ase: the deck
expanded by its group, the counts reduced, a molecule whole. Without ase a deck that lists every atom (group 1) or
holds one element is read right from its own atom lines; any other deck keeps the formula it had (the atom-line
formula, ``extract_formula_from_d12``, which is not changed) and says once that it can be wrong.

Each form runs in a subprocess: without ase, ``ase`` is blocked by an import hook, so a module this process
already imported cannot hide it. Decks: the 46 of examples/suite, the 8 of tests/data/lowdim_groups/decks (as
.d12, as tests/test_lowdim_deck_read.py copies them) and two phonon-band decks written below.
"""
import importlib.util
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

from conftest import REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite"
PIN_DECKS = REPO_ROOT / "tests" / "data" / "lowdim_groups" / "decks"
HAS_ASE = importlib.util.find_spec("ase") is not None
FORMS = [pytest.param(True, id="with-ase"), pytest.param(False, id="without-ase")]

# deck: right, the atom-line formula (both forms), the formula registered without ase
SUITE_TABLE = """
1-porous/SOD/FREQ/SOD_freq.d12 SiO2 SiO SiO
1-porous/SOD/OPT/SOD_opt.d12 SiO2 SiO SiO
1-porous/SOD/SP/SOD_sp.d12 SiO2 SiO SiO
2-dense-3d/KNbO3/SPOLBP/KNbO3_l0_sp.d12 KNbO3 KNbO2 KNbO2
2-dense-3d/KNbO3/SPOLBP/KNbO3_l1_sp.d12 KNbO3 KNbO2 KNbO2
2-dense-3d/NiO/MAGNETIC/NiO/AFM-1/NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12 NiO Ni2O2 Ni2O2
2-dense-3d/NiO/MAGNETIC/NiO/AFM-2/NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12 NiO Ni2O Ni2O
2-dense-3d/NiO/MAGNETIC/NiO/FM/NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12 NiO NiO NiO
2-dense-3d/diamond/CPHF/diamond_cphf.d12 C C C
2-dense-3d/diamond/ELASTIC/diamond_elastic.d12 C C C
2-dense-3d/diamond/EOS/diamond_eos.d12 C C C
2-dense-3d/diamond/FREQ/diamond_freq.d12 C C C
2-dense-3d/diamond/OPT/diamond_opt.d12 C C C
2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.d12 C CO3 C
2-dense-3d/diamond/PHONON_DOS/diamond_phonon_dos.d12 C C C
2-dense-3d/diamond/QHA/diamond_qha.d12 C C C
2-dense-3d/diamond/SP/diamond_sp.d12 C C C
2-dense-3d/diamond/SPOLBP/diamond_disp_sp.d12 C C2 C
2-dense-3d/diamond/SPOLBP/diamond_ref_sp.d12 C C2 C
3-slab-2d/4LG_AA/OPT/4LG_AA_opt.d12 C C96 C
3-slab-2d/CrI3/MAGNETIC/CrI3/AFM-1/CrI3_SLAB_SP_symm_PBESOL03C_SOLDEF2MSVP.d12 CrI3 Cr2I6 CrI3
3-slab-2d/CrI3/MAGNETIC/CrI3/FM/CrI3_SLAB_SP_symm_PBESOL03C_SOLDEF2MSVP.d12 CrI3 Cr2I6 CrI3
3-slab-2d/graphene/OPT/graphene_opt.d12 C C C
3-slab-2d/graphene/SP/graphene_sp.d12 C C C
3-slab-2d/hBN/CPHF/hBN_cphf.d12 BN BN BN
3-slab-2d/hBN/ELASTIC/hBN_elastic.d12 BN BN BN
3-slab-2d/hBN/FREQ/hBN_freq.d12 BN BN BN
3-slab-2d/hBN/OPT/hBN_opt.d12 BN BN BN
3-slab-2d/hBN/PHONON_BAND/hBN_phonon_band.d12 BN BNF BNF
3-slab-2d/hBN/PHONON_DOS/hBN_phonon_dos.d12 BN BN BN
3-slab-2d/hBN/QHA/hBN_qha.d12 BN BN BN
3-slab-2d/hBN/SP/hBN_sp.d12 BN BN BN
3-slab-2d/hBN/SPOLBP/hBN_disp_sp.d12 BN BN BN
3-slab-2d/hBN/SPOLBP/hBN_ref_sp.d12 BN BN BN
4-polymer-1d/polyacetylene/CPHF/polyacetylene_cphf.d12 CH C2H2 CH
4-polymer-1d/polyacetylene/ELASTIC/polyacetylene_elastic.d12 CH C2H2 CH
4-polymer-1d/polyacetylene/FREQ/polyacetylene_freq.d12 CH C2H2 CH
4-polymer-1d/polyacetylene/OPT/polyacetylene_opt.d12 CH C2H2 CH
4-polymer-1d/polyacetylene/PHONON_BAND/polyacetylene_phonon_band.d12 CH C2H2 CH
4-polymer-1d/polyacetylene/PHONON_DOS/polyacetylene_phonon_dos.d12 CH C2H2 CH
4-polymer-1d/polyacetylene/QHA/polyacetylene_qha.d12 CH C2H2 CH
4-polymer-1d/polyacetylene/SP/polyacetylene_sp.d12 CH C2H2 CH
4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_disp_sp.d12 CH C2H2 CH
4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_ref_sp.d12 CH C2H2 CH
5-molecule-0d/EC/CPHF/EC_cphf.d12 C3H4O3 C3H4O3 C3H4O3
5-molecule-0d/EC/FREQ/EC_freq.d12 C3H4O3 C3H4O3 C3H4O3
5-molecule-0d/EC/OPT/EC_opt.d12 C3H4O3 C3H4O3 C3H4O3
5-molecule-0d/EC/PHONON_DOS/EC_phonon_dos.d12 C3H4O3 C3H4O3 C3H4O3
5-molecule-0d/EC/SP/EC_sp.d12 C3H4O3 C3H4O3 C3H4O3
5-molecule-0d/EC/SPOLBP/EC_disp_sp.d12 C3H4O3 C3H4O3 C3H4O3
5-molecule-0d/EC/SPOLBP/EC_ref_sp.d12 C3H4O3 C3H4O3 C3H4O3
"""
SUITE_ROWS = {r.split()[0]: tuple(r.split()[1:]) for r in SUITE_TABLE.strip().splitlines()}
# pin deck: right, the formula registered without ase (a molecule in a point group and urea's unread count keep
# the atom-line formula)
PIN_ROWS = {"benzene40": ("C6H6", "CH"), "methane1": ("CH4", "CH4"), "methane44": ("CH4", "CH"),
            "slab1": ("C", "C"), "slab2": ("C", "C"), "snx1": ("NS", "NS"), "snx4": ("NS", "NS"),
            "urea15": ("CN2H4O", "P")}
# the decks a phonon-band step writes for a material of two elements in a group other than 1: the SP deck with
# the diamond phonon-band deck's SCELPHONO..ENDFREQ block after its atoms; right, the atom-line formula
PHONON_SOURCES = {"KNbO3_phonon_band": ("2-dense-3d/KNbO3/SPOLBP/KNbO3_l1_sp.d12", "KNbO3", "KNbO5"),
                  "SOD_phonon_band": ("1-porous/SOD/SP/SOD_sp.d12", "SiO2", "SiO4")}
NOTE_SOD = ("SOD_sp.d12: the formula needs ase to read a deck in space group 217; read from its unique atoms it "
            "can be wrong: pip install ase (or conda install -c conda-forge ase)")

HOOK = """
import builtins
_real = builtins.__import__
def _blocked(name, *args, **kwargs):
    if name == "ase" or name.startswith("ase."):
        raise ImportError("No module named 'ase'")
    return _real(name, *args, **kwargs)
builtins.__import__ = _blocked
"""
# every live reader of a deck's formula, one deck at a time; the notes on stderr counted per deck
READ = """
import contextlib, io, json, sys
sys.path.insert(0, sys.argv[1])
from mace.codes.crystal import formula_extractor as FE
out = {}
for p in json.loads(sys.stdin.read()):
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        row = {"right": FE.material_info(d12_file=p).get("formula"), "scanner": FE.extract_formula_from_d12(p),
               "registration": FE.registration_info(p)["formula"],
               "completion": FE.extract_material_info_from_files(d12_file=p)[0]}
        row["again"] = FE.registration_info(p)["formula"]
    row["stderr"] = [ln for ln in err.getvalue().splitlines() if "formula" in ln]
    out[p] = row
print(json.dumps(out))
"""
# the fresh-database tool's material route on a fresh materials.db, one material per deck
FRESH = """
import contextlib, io, json, os, sys, tempfile
sys.path.insert(0, sys.argv[1])
from mace.database.utils import create_fresh_database as CFD
tmp = tempfile.mkdtemp(dir=sys.argv[2])
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    creator = CFD.WorkflowDatabaseCreator(workflow_dir=tmp, db_path=os.path.join(tmp, "m.db"))
out = {}
for n, p in enumerate(json.loads(sys.stdin.read())):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        creator._ensure_material_exists({"material_id": "m%d" % n, "input_d12_files": [p], "output_files": [],
                                         "workflow_id": "w"})
    with creator.db._get_connection() as conn:
        got = conn.execute("SELECT formula FROM materials WHERE material_id = ?", ("m%d" % n,)).fetchone()
    out[p] = {"stored": got[0] if got else None, "basic": creator._extract_formula_basic(p)}
print(json.dumps(out))
"""


def _env():
    return {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}


def _python(code, with_ase, args=(), stdin=None, cwd=None, timeout=600):
    if with_ase and not HAS_ASE:
        pytest.skip("ase is not installed")
    return subprocess.run([sys.executable, "-c", ("" if with_ase else HOOK) + code, *args], input=stdin,
                          capture_output=True, text=True, cwd=cwd or str(REPO_ROOT), env=_env(), timeout=timeout)


def _json(proc):
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def decks(tmp_path_factory):
    """name -> path of the pin decks (as .d12) and the two written phonon-band decks."""
    folder = tmp_path_factory.mktemp("decks")
    got = {}
    for src in sorted(PIN_DECKS.glob("*.deck")):
        got[src.stem] = folder / (src.stem + ".d12")
        shutil.copy(src, got[src.stem])
    phonon = (SUITE / "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.d12").read_text().split("\n")
    block = phonon[phonon.index("SCELPHONO"):phonon.index("ENDFREQ") + 1]
    for name, (src, _right, _scan) in PHONON_SOURCES.items():
        lines = (SUITE / src).read_text().split("\n")
        count = next(i for i, ln in enumerate(lines) if ln.strip().upper() == "CRYSTAL") + 4
        end = count + 1 + int(lines[count].strip())
        got[name] = folder / (name + ".d12")
        got[name].write_text("\n".join(lines[:end] + block + lines[end:]))
    return got


@lru_cache(maxsize=None)
def _read(with_ase, paths):
    return _json(_python(READ, with_ase, [str(REPO_ROOT)], stdin=json.dumps(list(paths))))


def _suite(with_ase):
    return _read(with_ase, tuple(str(SUITE / d) for d in sorted(SUITE_ROWS)))


def test_the_table_names_every_suite_deck():
    assert sorted(str(p.relative_to(SUITE)) for p in SUITE.rglob("*.d12")) == sorted(SUITE_ROWS)


@pytest.mark.parametrize("with_ase", FORMS)
@pytest.mark.parametrize("deck", sorted(SUITE_ROWS))
def test_a_suite_deck_registers_its_formula(with_ase, deck):
    right, _scan, without = SUITE_ROWS[deck]
    row = _suite(with_ase)[str(SUITE / deck)]
    want = right if with_ase else without
    assert (row["registration"], row["completion"]) == (want, want)


@pytest.mark.parametrize("with_ase", FORMS)
def test_the_atom_line_formula_is_unchanged(with_ase):
    got = {d: r["scanner"] for d, r in _suite(with_ase).items()}
    assert got == {str(SUITE / d): r[1] for d, r in SUITE_ROWS.items()}


@pytest.mark.parametrize("with_ase", FORMS)
def test_a_pin_deck_registers_its_formula(with_ase, decks):
    rows = _read(with_ase, tuple(str(decks[n]) for n in sorted(PIN_ROWS)))
    got = {n: (rows[str(decks[n])]["registration"], rows[str(decks[n])]["completion"]) for n in PIN_ROWS}
    assert got == {n: (r[0], r[0]) if with_ase else (r[1], r[1]) for n, r in PIN_ROWS.items()}


@pytest.mark.parametrize("with_ase", FORMS)
def test_a_deck_of_two_elements_in_another_group_keeps_its_formula_without_ase(with_ase, decks):
    # the atom-line formula is what a re-ingest with ase recognizes and repairs (KNbO5 -> KNbO3): any other wrong
    # value would stay wrong
    rows = _read(with_ase, tuple(str(decks[n]) for n in sorted(PHONON_SOURCES)))
    for name, (_src, right, scan) in PHONON_SOURCES.items():
        row = rows[str(decks[name])]
        assert row["scanner"] == scan
        assert (row["registration"], row["completion"]) == ((right, right) if with_ase else (scan, scan))


@pytest.mark.parametrize("with_ase", FORMS)
def test_a_registered_formula_is_right_or_the_atom_line_formula(with_ase, decks):
    rows = dict(_suite(with_ase))
    rows.update(_read(with_ase, tuple(str(decks[n]) for n in sorted(PIN_ROWS))))
    right = {str(SUITE / d): r[0] for d, r in SUITE_ROWS.items()}
    right.update({str(decks[n]): r[0] for n, r in PIN_ROWS.items()})
    odd = {p: (r["registration"], r["completion"], r["scanner"]) for p, r in rows.items()
           if {r["registration"], r["completion"]} - {right[p], r["scanner"]}}
    assert odd == {}


def test_a_deck_read_from_its_unique_atoms_says_so_once():
    rows = _read(False, tuple(str(SUITE / d) for d in ("1-porous/SOD/SP/SOD_sp.d12",
                                                       "4-polymer-1d/polyacetylene/SP/polyacetylene_sp.d12",
                                                       "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.d12")))
    sod, chain, diamond = (rows[str(SUITE / d)] for d in ("1-porous/SOD/SP/SOD_sp.d12",
                                                           "4-polymer-1d/polyacetylene/SP/polyacetylene_sp.d12",
                                                           "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.d12"))
    assert sod["stderr"] == [NOTE_SOD]          # four reads of the deck in one process, one note
    assert (sod["registration"], sod["again"]) == ("SiO", "SiO")
    assert chain["stderr"] == [] and diamond["stderr"] == []


@pytest.mark.skipif(not HAS_ASE, reason="ase is not installed")
def test_a_deck_read_with_ase_says_nothing():
    row = _read(True, (str(SUITE / "1-porous/SOD/SP/SOD_sp.d12"),))[str(SUITE / "1-porous/SOD/SP/SOD_sp.d12")]
    assert row["stderr"] == [] and row["registration"] == "SiO2"


def _cli(args, cwd, env, with_ase=True, timeout=900):
    launcher = ("import os, runpy, sys\nsys.argv = sys.argv[1:]\nsys.path.insert(0, os.path.dirname(sys.argv[0]))\n"
                "runpy.run_path(sys.argv[0], run_name='__main__')\n")
    return subprocess.run([sys.executable, "-c", ("" if with_ase else HOOK) + launcher, str(REPO_ROOT / "mace_cli"),
                           "--no-banner", *args], cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=timeout)


def _home_env(tmp, base=None):
    env = {k: v for k, v in (base or os.environ).items() if k not in ("PYTHONPATH", "MACE_HOME")}
    env.update(HOME=str(tmp / "home"), XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"),
               XDG_DATA_HOME=str(tmp / "data"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none")
    for k in ("COLORTERM", "NO_COLOR"):
        env.pop(k, None)
    (tmp / "home").mkdir(exist_ok=True)
    return env


@pytest.mark.skipif(not HAS_ASE, reason="the repair reads the structure with ase")
def test_a_stored_atom_line_formula_is_repaired_by_the_next_ingest(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    stem = SUITE / "4-polymer-1d/polyacetylene/SP/polyacetylene_sp"
    shutil.copy(stem.with_suffix(".d12"), runs / "polyacetylene_sp.d12")
    (runs / "polyacetylene_sp.out").write_text(lzma.open(str(stem) + ".out.xz", "rt", errors="replace").read())
    env, db = _home_env(tmp_path), runs / "materials.db"
    ingest = ["analyze", "--extract-properties", str(runs), "--db-path", str(db)]
    first = _cli(ingest, tmp_path, env)
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]
    with sqlite3.connect(db) as con:
        (mid,), = con.execute("SELECT material_id FROM materials").fetchall()
    for stored, after in (("C2H2", "CH"), ("CH", "CH")):
        with sqlite3.connect(db) as con:
            con.execute("UPDATE materials SET formula = ? WHERE material_id = ?", (stored, mid))
        again = _cli(ingest, tmp_path, env)
        assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-2000:]
        with sqlite3.connect(db) as con:
            assert con.execute("SELECT formula FROM materials WHERE material_id = ?", (mid,)).fetchone()[0] == after


@pytest.mark.parametrize("with_ase", FORMS)
@pytest.mark.parametrize("deck,sequence,right,without", [
    ("3-slab-2d/hBN/PHONON_BAND/hBN_phonon_band.d12", "FREQ", "BN", "BNF"),
    ("4-polymer-1d/polyacetylene/SP/polyacetylene_sp.d12", "SP", "CH", "CH"),
])
def test_a_workflow_launch_registers_the_formula(tmp_path, with_ase, deck, sequence, right, without):
    if with_ase and not HAS_ASE:
        pytest.skip("ase is not installed")
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / "fs")
    root = tmp_path / "decks"
    root.mkdir()
    shutil.copy(SUITE / deck, root / Path(deck).name)
    (root / "spec.json").write_text(json.dumps({"version": 1, "sequence": [sequence],
                                                "inputs": {"type": "d12", "files": [Path(deck).name]}}))
    env = _home_env(tmp_path, fake.env)
    plan = _cli(["workflow", "--spec", "spec.json", "--write-plan", "--json"], root, env, with_ase)
    assert plan.returncode == 0, plan.stdout[-2000:] + plan.stderr[-2000:]
    plan = json.loads(plan.stdout)
    launch = _cli(plan["launch"][1:], root, env, with_ase)
    assert launch.returncode == 0, launch.stdout[-2000:] + launch.stderr[-2000:]
    with sqlite3.connect(root / f".mace_context_{plan['workflow_id']}" / "materials.db") as con:
        assert [r[0] for r in con.execute("SELECT formula FROM materials")] == [right if with_ase else without]


@pytest.mark.parametrize("with_ase", FORMS)
def test_the_fresh_database_tool_stores_the_formula_it_can_be_sure_of(tmp_path, with_ase, decks):
    unread = tmp_path / "external.d12"
    unread.write_text("a deck with no geometry of its own\nEXTERNAL\nEND\n99 0\nEND\n")
    names = {"hBN_phonon_band": SUITE / "3-slab-2d/hBN/PHONON_BAND/hBN_phonon_band.d12",
             "polyacetylene_sp": SUITE / "4-polymer-1d/polyacetylene/SP/polyacetylene_sp.d12",
             "SOD_sp": SUITE / "1-porous/SOD/SP/SOD_sp.d12", "external": unread}
    rows = _json(_python(FRESH, with_ase, [str(REPO_ROOT), str(tmp_path)],
                         stdin=json.dumps([str(p) for p in names.values()])))
    got = {n: rows[str(p)]["stored"] for n, p in names.items()}
    basic = {n: rows[str(p)]["basic"] for n, p in names.items()}
    assert basic["hBN_phonon_band"] == "Material_12elements"
    if with_ase:
        assert got == {"hBN_phonon_band": "BN", "polyacetylene_sp": "CH", "SOD_sp": "SiO2",
                       "external": basic["external"]}
    else:
        # a deck the layer cannot be sure of keeps what the tool stored before, byte for byte
        assert got == {"hBN_phonon_band": basic["hBN_phonon_band"], "polyacetylene_sp": "CH",
                       "SOD_sp": basic["SOD_sp"], "external": basic["external"]}


@pytest.mark.parametrize("with_ase", FORMS)
def test_the_fresh_database_tool_run_as_a_script(tmp_path, with_ase):
    if with_ase and not HAS_ASE:
        pytest.skip("ase is not installed")
    folder = tmp_path / "outputs" / "workflow_1" / "step_001_SP"
    for name, deck in (("polyacetylene", "4-polymer-1d/polyacetylene/SP/polyacetylene_sp.d12"),
                       ("hBN", "3-slab-2d/hBN/PHONON_BAND/hBN_phonon_band.d12")):
        (folder / name).mkdir(parents=True)
        shutil.copy(SUITE / deck, folder / name / Path(deck).name)
    script = REPO_ROOT / "mace" / "database" / "utils" / "create_fresh_database.py"
    launcher = ("import os, runpy, sys\nsys.argv = sys.argv[1:]\nsys.path[:0] = [os.path.dirname(sys.argv[0]), %r]\n"
                "runpy.run_path(sys.argv[0], run_name='__main__')\n" % str(REPO_ROOT))
    db = tmp_path / "fresh.db"
    proc = subprocess.run([sys.executable, "-c", ("" if with_ase else HOOK) + launcher, str(script), "--workflow-dir",
                           str(tmp_path / "outputs"), "--db-path", str(db), "--force"], cwd=str(tmp_path),
                          env=_home_env(tmp_path), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=900)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    with sqlite3.connect(db) as con:
        got = dict(con.execute("SELECT material_id, formula FROM materials"))
    assert got == {"polyacetylene": "CH", "hBN": "BN" if with_ase else "Material_12elements"}
