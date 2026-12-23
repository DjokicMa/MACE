"""A file with an infinite or NaN cell or position on the routes that hand a cell to spglib without the GUI's reader:
``mace preopt``, ``mace convert`` (CRYSTAL decks and ``--code``), ``mace workflow``, ``mace plotting --structure``, MCP's
deck preview and the job sizes. spglib ends the whole process on such a number (a segmentation fault), so each route
runs in a child process: it says what is wrong and ends with its ordinary error status. A good file is read as before.

The expected space groups are the ones the good files are written in (rock salt, No. 225; International Tables A).
"""
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

pytest.importorskip("spglib")
SAID = "the cell or the position of an atom is not a finite number"
ase_only = pytest.mark.skipif(importlib.util.find_spec("ase") is None, reason="MACE reads structure files with ASE")

EXTXYZ = '2\nLattice="{a} 0 0 0 4 0 0 0 5" Properties=species:S:1:pos:R:3 pbc="{p}"\nC 0 0 0\nC {x} 1 1\n'
CIF = """data_x
_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {a}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma {g}
_symmetry_space_group_name_H-M '{s}'
_symmetry_Int_Tables_number {n}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Mg1 Mg 0 0 0
O1 O {x} 0.5 0.5
"""
P1, ROCKSALT = {"s": "P 1", "n": 1}, {"s": "F m -3 m", "n": 225}
DECK = "t\nCRYSTAL\n0 0 0\n225\n{a}\n2\n12 0 0 0\n8 {x} 0.5 0.5\nENDGEOM\nEND\nEND\n"
CIFS = {"cell_nan.cif": CIF.format(a="nan", g=90, x=0.5, **P1), "cell_inf.cif": CIF.format(a="inf", g=90, x=0.5, **P1),
        "angle_nan.cif": CIF.format(a=4.2, g="nan", x=0.5, **P1), "atom_nan.cif": CIF.format(a=4.2, g=90, x="nan", **P1),
        "cell_nan_225.cif": CIF.format(a="nan", g=90, x=0.5, **ROCKSALT),
        "atom_inf_225.cif": CIF.format(a=4.2, g=90, x="inf", **ROCKSALT)}
#: finite angles that form no cell: the vectors made from them hold NaN
ANGLES = {"flat.cif": (CIF.format(a=4.2, g=180, x=0.5, **P1), "the angles alpha 90, beta 90 and gamma 180 form no cell"),
          "closed.cif": (CIF.format(a=4.2, g=0, x=0.5, **P1), "gamma 0 form no cell"),
          "wide.cif": (CIF.format(a=4.2, g=170, x=0.5, **P1).replace("alpha 90", "alpha 10").replace("beta 90", "beta 10"),
                       "the angles alpha 10, beta 10 and gamma 170 form no cell")}
OTHERS = {"cell_inf.extxyz": EXTXYZ.format(a="inf", x=1, p="T T T"), "atom_nan.extxyz": EXTXYZ.format(a=3, x="nan", p="T T T"),
          "slab_nan.extxyz": EXTXYZ.format(a=3, x="nan", p="T T F"),
          "cell_inf.vasp": "x\n1.0\n3 0 0\n0 inf 0\n0 0 5\nC\n1\nDirect\n0 0 0\n",
          "cell_nan.d12": DECK.format(a="nan", x=0.5), "atom_inf.d12": DECK.format(a=4.2, x="inf")}
GOOD_CIF = CIF.format(a=4.2, g=90, x=0.5, **ROCKSALT)
OPTIONS = REPO_ROOT / "tests" / "data" / "mixed" / "smoke-water" / "water_sp.handoff" / "cif2d12_options.json"


def _env(tmp):
    home = tmp / "home"
    home.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MACE_") and k != "PYTHONPATH"}
    return dict(env, HOME=str(home), XDG_CONFIG_HOME=str(home / "c"), XDG_CACHE_HOME=str(home / "k"),
                XDG_DATA_HOME=str(home / "d"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg",
                MACE_LOCAL_QUEUE_DIR=os.path.join(os.devnull, "mace-local-queue"))


def _mace(tmp, cwd, *args):
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *args], cwd=str(cwd), env=_env(tmp),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)


def _folder(tmp, name, text):
    folder = tmp / "work"
    folder.mkdir()
    (folder / name).write_text(text)
    return folder


def _refused(p, status, said=SAID):
    out = p.stdout + p.stderr
    assert p.returncode == status, (p.returncode, out[-2000:])
    assert said in out and "Traceback" not in out, out[-2000:]


@ase_only
@pytest.mark.parametrize("name", [*CIFS, *OTHERS])
def test_preopt(tmp_path, name):
    work = _folder(tmp_path, name, {**CIFS, **OTHERS}[name])
    _refused(_mace(tmp_path, work, "preopt", name), 1)
    assert [f.name for f in work.iterdir()] == [name]


@ase_only
@pytest.mark.parametrize("name", CIFS)
def test_plotting_structure(tmp_path, name):
    work = _folder(tmp_path, name, CIFS[name])
    _refused(_mace(tmp_path, work, "plotting", "--structure", name), 2)


@ase_only
def test_plotting_a_good_structure(tmp_path):
    work = _folder(tmp_path, "good.cif", GOOD_CIF)
    p = _mace(tmp_path, work, "plotting", "--structure", "good.cif")
    assert p.returncode == 0 and list(work.rglob("good_view0.svg")), (p.stdout + p.stderr)[-2000:]


def _options(work, **changes):
    options = {**json.loads(OPTIONS.read_text()), "dimensionality": "CRYSTAL", **changes}
    (work / "options.json").write_text(json.dumps(options))


@ase_only
@pytest.mark.parametrize("handling", ["SPGLIB", "CIF", "P1"])
@pytest.mark.parametrize("name", CIFS)
def test_convert_writes_no_deck(tmp_path, name, handling):
    work = _folder(tmp_path, name, CIFS[name])
    _options(work, symmetry_handling=handling)
    _refused(_mace(tmp_path, work, "convert", "--batch", "--options-file", "options.json", "--output-dir", "out"), 1)
    assert not list(work.rglob("*.d12"))


@ase_only
@pytest.mark.parametrize("dimensionality,handling", [("CRYSTAL", "SPGLIB"), ("CRYSTAL", "CIF"), ("CRYSTAL", "P1"),
                                                     ("SLAB", "SPGLIB"), ("MOLECULE", "CIF")])
@pytest.mark.parametrize("name", ANGLES)
def test_convert_with_angles_that_form_no_cell(tmp_path, name, dimensionality, handling):
    text, said = ANGLES[name]
    work = _folder(tmp_path, name, text)
    _options(work, symmetry_handling=handling, dimensionality=dimensionality)
    _refused(_mace(tmp_path, work, "convert", "--batch", "--options-file", "options.json", "--output-dir", "out"), 1, said)
    assert not list(work.rglob("*.d12"))


@ase_only
def test_a_workflow_names_the_angles(tmp_path):
    text, said = ANGLES["flat.cif"]
    work = _folder(tmp_path, "flat.cif", text)
    _refused(_mace(tmp_path, work, "workflow", "--quick-start", "--cif-dir", ".", "--workflow", "basic_opt"), 1, said)


@pytest.mark.parametrize("angles,volume", [((90, 90, 90), True), ((60, 60, 60), True), ((119.9, 119.9, 119.9), True),
                                           ((1, 1, 1), True), ((90, 90, 179), True), ((120, 120, 120), False),
                                           ((90, 90, 180), False), ((10, 10, 170), False), ((30, 40, 75), False)])
def test_the_angles_of_a_cell(angles, volume):
    """Three angles form a cell when their sum is under 360 and each is under the sum of the other two."""
    from mace.utils.spg import check_cellpar
    a, b, g = angles
    assert (a + b + g < 360 and a < b + g and b < a + g and g < a + b) == volume
    if volume:
        check_cellpar((4, 5, 6, *angles))
    else:
        with pytest.raises(ValueError, match="form no cell"):
            check_cellpar((4, 5, 6, *angles))


# --- a run's output ---------------------------------------------------------------------------------------------------

#: the last primitive cell and first atom of diamond's optimization, as CRYSTAL prints them
RUN = REPO_ROOT / "tests" / "data" / "existing_calcs" / "dia_opt"
OUT_LINES = {"cell": ("    2.50656004     2.50656004     2.50656004    60.000000", "           nan     2.50656004     2.50656004    60.000000"),
             "position": ("     1 T   6 C     1.250000000000E-01", "     1 T   6 C                    nan")}


def _run_output(tmp, bad=None):
    text = RUN.with_suffix(".out").read_text()
    if bad:
        old, new = OUT_LINES[bad]
        assert len(old) == len(new) and old in text
        text = text.replace(old, new)
    work = _folder(tmp, "dia_opt.out", text)
    (work / "dia_opt.d12").write_text(RUN.with_suffix(".d12").read_text())
    (work / "dia_opt.f9").write_text("")               # opt2d3 asks only that the wavefunction is there
    return work


BAND = ("opt2d3", "-i", "dia_opt.out", "-t", "BAND", "--non-interactive", "-o", "d3")
VERIFY = ("opt2cif", "dia_opt.out", "--output-dir", "cifs", "--preserve-symmetry", "--verify")


@ase_only
@pytest.mark.parametrize("bad", OUT_LINES)
def test_a_band_deck_from_a_run(tmp_path, bad):
    pytest.importorskip("seekpath")
    work = _run_output(tmp_path, bad)
    p = _mace(tmp_path, work, *BAND)
    assert p.returncode > 0 and SAID in p.stdout + p.stderr and "Traceback" not in p.stderr, (p.returncode, p.stdout[-2000:], p.stderr[-2000:])
    assert not list(work.rglob("*.d3"))


@ase_only
@pytest.mark.parametrize("bad", OUT_LINES)
def test_a_verified_cif_from_a_run(tmp_path, bad):
    p = _mace(tmp_path, _run_output(tmp_path, bad), *VERIFY)
    assert p.returncode >= 0 and SAID in p.stdout + p.stderr and "Traceback" not in p.stderr, (p.returncode, p.stdout[-2000:], p.stderr[-2000:])


@ase_only
def test_a_good_run(tmp_path):
    pytest.importorskip("seekpath")
    work = _run_output(tmp_path)
    p = _mace(tmp_path, work, *BAND)
    assert p.returncode == 0 and list(work.rglob("*.d3")), (p.stdout + p.stderr)[-2000:]
    p = _mace(tmp_path, work, *VERIFY)
    assert p.returncode == 0 and list(work.rglob("*.cif")) and SAID not in p.stdout, (p.stdout + p.stderr)[-2000:]


# --- the menus and Batch Setup: decks only, nothing is submitted --------------------------------------------------------

@ase_only
@pytest.mark.parametrize("command,answers,status", [("plotting", "1\n" + "\n" * 7, (0, 2)), ("convert", "\n" * 60, (1,))])
@pytest.mark.parametrize("name", ["cell_nan.cif", "flat.cif"])
def test_the_terminal_menus(tmp_path, command, answers, status, name):
    """The menu of ``mace plotting`` and the questions of ``mace convert``, each answered with its defaults."""
    text, said = ANGLES[name] if name in ANGLES else (CIFS[name], SAID)
    work = _folder(tmp_path, name, text)
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", command], cwd=str(work), env=_env(tmp_path),
                       input=answers, capture_output=True, text=True, timeout=300)
    out = p.stdout + p.stderr
    assert p.returncode in status and said in out and "Traceback" not in out, (p.returncode, out[-2000:])
    assert not list(work.rglob("*.d12"))


@ase_only
def test_batch_setup(tmp_path, monkeypatch):
    """Preview and Write for a folder with one good and three bad files: the good deck, a reason for each other file,
    and a server that lives."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests" / "gui"))
    import submit_util as SU
    s = SU.Served(tmp_path / "served")
    bad = {"cell_nan.cif": CIFS["cell_nan.cif"], "atom_inf_225.cif": CIFS["atom_inf_225.cif"], "flat.cif": ANGLES["flat.cif"][0]}
    try:
        for name, text in {**bad, "good.cif": GOOD_CIF}.items():
            (s.root / name).write_text(text)
        status, plan = s.task_result(s.req("api/batch/plan", {"folder": "", "files": [*bad, "good.cif"], "calc": "OPT",
                                                              "template_answers": {}, "overrides": {}, "wait": 1}), timeout=600)
        assert status == 200, plan
        rows = {f["rel"]: json.dumps(f) for f in plan["files"]}
        for name in bad:
            assert (ANGLES["flat.cif"][1] if name == "flat.cif" else SAID) in rows[name], rows[name]
        s.task_result(s.req("api/batch/write", {"batch_id": plan["batch_id"], "wait": 1, "name": "out"}), timeout=600)
        assert [d.name.startswith("good") for d in s.root.rglob("*.d12")] == [True]
        assert s.req("api/structure?path=good.cif")[0] == 200
    finally:
        s.stop()


def _child(tmp, code):
    p = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r})\n{code}"], cwd=str(tmp),
                       env=_env(tmp), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, (p.returncode, p.stderr[-2000:])
    return p.stdout.strip().splitlines()[-1]


PWO = REPO_ROOT / "examples" / "suite" / "qe" / "2-dense-3d" / "NiO" / "SP" / "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04.pwo"


@pytest.mark.parametrize("old,new,group", [("", "", 166),              # NiO's antiferromagnetic cell, R-3m
                                           ("a(1) = (   0.288675", "a(1) = (        nan", None),
                                           ("tau(   3) = (   0.0000000", "tau(   3) = (         inf", None)])
def test_quantum_espresso_results(tmp_path, old, new, group):
    """The run's results are read; a structure without finite numbers has no space group."""
    text = PWO.read_text()
    assert old in text
    (tmp_path / "run.pwo").write_text(text.replace(old, new) if old else text)
    got = _child(tmp_path, "from pathlib import Path\nfrom mace.codes.qe import read\n"
                 "print({k: v for k, v in read.extract(Path('run.pwo'), 'm', 'c').items() if 'space_group' in k})")
    assert ("166" in got) == (group == 166), got


@ase_only
@pytest.mark.parametrize("pbc", ["T T T", "T T F", "F F F"])
def test_a_nan_lattice_is_no_molecule(tmp_path, pbc):
    (tmp_path / "x.extxyz").write_text(EXTXYZ.format(a="nan", x=1, p=pbc))
    got = _child(tmp_path, "from pathlib import Path\nfrom mace.gui import structures\n"
                 "try:\n    print(structures.read_structure(Path('x.extxyz'))['pbc'])\nexcept ValueError as exc:\n    print(exc)")
    assert got.endswith(SAID)


def _bad_output(value):
    """The run's output with ``value`` as the first atom's x in its last geometries."""
    text = RUN.with_suffix(".out").read_text()
    old = OUT_LINES["position"][0]
    assert old in text
    return text.replace(old, "     1 T   6 C                    " + value)


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_fort34(tmp_path, value):
    """Line 21 of the file is its second operator's last row: a number there leaves the file two readings, and each
    reading's group is asked of spglib."""
    lines = (REPO_ROOT / "tests" / "data" / "fort34" / "Se_P31_crystal23.f34").read_text().split("\n")
    lines[20], n = re.subn(r"-?\d+\.\d+(E[+-]\d+)?", value, lines[20], count=1)
    assert n == 1
    (tmp_path / "x.f34").write_text("\n".join(lines))
    assert _child(tmp_path, "from mace.utils import fort34\ntry:\n    fort34.read('x.f34')\nexcept ValueError:\n    pass\n"
                  "print('lives')") == "lives"


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_a_database_build(tmp_path, value):
    """Two outputs of one name without decks: the structures they print are compared through spglib."""
    for name, text in (("a", RUN.with_suffix(".out").read_text()), ("b", _bad_output(value))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "dia_opt.out").write_text(text)
    assert _child(tmp_path, "sys.argv = ['populate', '.', '--db', 'm.db']\n"
                  "from mace.database import populate_completed_jobs as p\np.main()\nprint('lives')") == "lives"


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_a_phonopy_set(tmp_path, value):
    pytest.importorskip("phonopy")
    work = _folder(tmp_path, "p.out", _bad_output(value))
    deck = RUN.with_suffix(".d12").read_text().split("\n")
    if "SPINLOCK" in deck:              # a phonopy set refuses a SPINLOCK parent before it reads the cell
        i = deck.index("SPINLOCK")
        del deck[i:i + 2]
    (work / "p.d12").write_text("\n".join(deck))
    p = _mace(tmp_path, work, "opt2d12", "--out-file", "p.out", "--d12-file", "p.d12", "--non-interactive",
              "--calc-type", "PHONOPY", "--dim", "2 2 2", "--output-dir", "ph")
    out = p.stdout + p.stderr
    assert p.returncode > 0 and SAID in out and "Traceback" not in out, (p.returncode, out[-2000:])
    assert not list((work / "ph").rglob("*.d12"))


@ase_only
@pytest.mark.parametrize("name", ANGLES)
def test_the_structure_reader_names_the_angles(tmp_path, name):
    """The reader of the GUI, MCP, ``mace analyze`` and ``mace supercell``."""
    text, said = ANGLES[name]
    work = _folder(tmp_path, name, text)
    _refused(_mace(tmp_path, work, "analyze", "pxrd", name), 2, said)
    _refused(_mace(tmp_path, work, "supercell", name), 2, said)
    assert [f.name for f in work.iterdir()] == [name]


@ase_only
def test_the_builder_s_candidates_and_the_names(tmp_path):
    """Files MACE reads on its own (a screen's candidates, the outputs a database build compares): no group, no crash."""
    got = _child(tmp_path, "from ase import Atoms\nfrom mace.builder import funnel, screen\nfrom pathlib import Path\n"
                 "a = Atoms('C2', [[0, 0, 0], [float('nan'), 1, 1]], cell=[3, 4, 5], pbc=True)\n"
                 "assert screen._spglib_key(a, 1e-3) is None\n"
                 "try:\n    funnel.write_cif(Path('x.cif'), a, 3, name='x', header=[])\nexcept ValueError as exc:\n    print(exc)")
    assert got == SAID


@ase_only
def test_convert_a_good_structure(tmp_path):
    work = _folder(tmp_path, "good.cif", GOOD_CIF)
    _options(work, symmetry_handling="SPGLIB")
    p = _mace(tmp_path, work, "convert", "--batch", "--options-file", "options.json", "--output-dir", "out")
    (deck,) = work.rglob("*.d12")
    assert p.returncode == 0 and deck.read_text().splitlines()[1:5] == ["CRYSTAL", "0 0 0", "225", "4.20000000"], deck.read_text()


@ase_only
@pytest.mark.parametrize("code,args", [("qe", ("--calc-type", "SP", "--method-functional", "PBE")),
                                       ("lammps", ("--calc-type", "OPT"))])
@pytest.mark.parametrize("name", CIFS)
def test_convert_for_another_code(tmp_path, code, args, name):
    work = _folder(tmp_path, name, CIFS[name])
    _refused(_mace(tmp_path, work, "convert", "--code", code, "--batch", name, *args, "--output-dir", "out"), 2)


@ase_only
@pytest.mark.parametrize("name", CIFS)
def test_workflow(tmp_path, name):
    work = _folder(tmp_path, name, CIFS[name])
    _refused(_mace(tmp_path, work, "workflow", "--quick-start", "--cif-dir", ".", "--workflow", "basic_opt"), 1)


@ase_only
def test_mcp_deck_preview(tmp_path):
    from test_mcp_server import Client
    work = _folder(tmp_path, "cell_nan.cif", CIFS["cell_nan.cif"])
    (work / "good.cif").write_text(GOOD_CIF)
    c = Client(work, "--transport", "builtin", env={"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
                                                    "MACE_GUI_HISTORY_DIR": str(tmp_path / "h")})
    try:
        c.initialize()
        r = c.call("setup_d12_preview", {"structure": "cell_nan.cif", "template": "quick_screen"})
        assert r.get("isError") and SAID in r["content"][0]["text"], r
        assert not c.call("setup_d12_preview", {"structure": "good.cif", "template": "quick_screen"}).get("isError")     # the server lives
    finally:
        c.close()


@ase_only
@pytest.mark.parametrize("name", [*CIFS, "cell_nan.d12", "atom_inf.d12"])
def test_the_job_size_lives(tmp_path, name):
    """The size of a job whose structure cannot be read is unknown, or counted without the symmetry."""
    work = _folder(tmp_path, name, {**CIFS, **OTHERS}[name])
    what = "deck_size" if name.endswith(".d12") else "cif_size"
    p = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                        f"from mace.submission import resources_suggest as r\nr.{what}({name!r}, 'SP')\nprint('lives')"],
                       cwd=str(work), env=_env(tmp_path), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and p.stdout.strip().endswith("lives"), (p.returncode, p.stderr[-2000:])


def test_a_magnetic_cif_names_the_number(tmp_path):
    from mace.utils import mcif
    text = (REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif").read_text()
    lines = [("_cell_length_a nan" if x.startswith("_cell_length_a ") else x) for x in text.splitlines()]
    assert "_cell_length_a nan" in lines
    (tmp_path / "bad.mcif").write_text("\n".join(lines) + "\n")
    with pytest.raises(mcif.McifError, match="_cell_length_a 'nan' is not a number"):
        mcif.read_mcif(tmp_path / "bad.mcif")


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_the_check(value):
    from mace.utils.spg import check_cell
    with pytest.raises(ValueError, match=SAID):
        check_cell([[4, 0, 0], [0, 4, 0], [0, 0, value]], [[0, 0, 0]])
    with pytest.raises(ValueError, match=SAID):
        check_cell([[4, 0, 0], [0, 4, 0], [0, 0, 4]], [[0, 0, 0], [0.5, value, 0]])


def test_numbers_that_stay_allowed():
    """spglib answers these itself ("no symmetry", or a group), so the check leaves them alone."""
    from mace.utils.spg import check_cell
    check_cell([[4, 0, 0], [0, 5, 0], [0, 0, -6]], [[0, 0, 0]])                   # left-handed
    check_cell([[4, 0, 0], [8, 0, 0], [0, 0, 4]], [[0, 0, 0]])                    # no volume
    check_cell([[1e5, 0, 0], [0, 1e5, 0], [0, 0, 1e5]], [[1e10, -3, 0]])
    check_cell([[4, 0, 0], [0, 4, 0], [0, 0, 4]], [])
