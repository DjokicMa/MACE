"""Several magnetic orderings in one workflow: the fan-out at the first step (MAG-SPEC §12.3 items 1 to 5), through
``mace_cli workflow --spec ... --write-plan`` and ``mace_cli workflow --execute`` with the logging fake SLURM
(tests/fake_slurm.py) first on PATH, as ``tests/test_names_workflow_cif.py`` runs a workflow file.

Each structure the plan lists gets its study in ``step_001_<TYPE>/<run name>/``; a branched structure one folder and
one job per ordering, named as the engine names a branch child (``NiO_sp_f2``), with the pointer to its ordering,
its own job script and scratch folder, and a row with ``frame_branch`` and the display copy ``magnetic``; a structure
with one ordering runs unbranched. The flat conversion gets only the structures no ordering lists. A second
``--execute`` makes nothing that exists. A workflow without orderings writes its job script, metadata file and row as
before (``job_name`` is optional).
"""
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from helpers import MACE_CLI
from test_mag_b_study import NIO_CIF

pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

DIAMOND_CIF = """data_diamond
_cell_length_a 3.567
_cell_length_b 3.567
_cell_length_c 3.567
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F d -3 m'
_symmetry_Int_Tables_number 227
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0 0 0
"""
RULE = {"order": "antiferromagnetic", "cell": "2x", "pick": "first:3", "with_fm": True}
IDS = ["FM", "AFM-1", "AFM-2"]


def _env(tmp, fake):
    env = dict(fake.env, HOME=str(tmp / "home"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none",
               USER="tester", XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"),
               XDG_DATA_HOME=str(tmp / "data"), MACE_NO_BANNER="1")
    for k in list(env):
        if k.startswith("MACE_SLURM_") or k in ("PYTHONPATH", "MACE_HOME", "MACE_DEV_FAKE_CODES", "MACE_WORKFLOW_ID",
                                                "COLORTERM", "TERM", "NO_COLOR"):
            env.pop(k)
    (tmp / "home").mkdir(parents=True, exist_ok=True)
    return env


def _mace(cwd, env, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1200)


def _ok(p):
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


class Run:
    """One temporary workflow folder with its fake SLURM: write the plan of a spec, execute it."""

    def __init__(self, tmp):
        self.fake = FakeSlurm(tmp / "fs")
        self.env = _env(tmp, self.fake)
        self.root = tmp / "wf"
        self.root.mkdir()
        self.tmp = tmp

    def file(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def plan(self, spec):
        (self.root / "spec.json").write_text(json.dumps(spec))
        doc = json.loads(_ok(_mace(self.root, self.env, "workflow", "--spec", "spec.json", "--write-plan",
                                   "--json")).stdout)
        self.wid, self.plan_file = doc["workflow_id"], doc["plan_file"]
        return doc

    def execute(self, *extra):
        return _mace(self.root, self.env, "workflow", "--execute", self.plan_file, *extra)

    @property
    def step(self):
        return self.root / "workflow_outputs" / self.wid / "step_001_SP"

    @property
    def db(self):
        return self.root / f".mace_context_{self.wid}" / "materials.db"

    def rows(self):
        con = sqlite3.connect(str(self.db))
        con.row_factory = sqlite3.Row
        try:
            out = [dict(r) for r in con.execute("SELECT * FROM calculations ORDER BY created_at, rowid")]
        finally:
            con.close()
        for r in out:
            r["settings"] = json.loads(r.get("settings_json") or "{}")
        return out

    def sbatch(self):
        return len(self.fake.calls("sbatch"))

    def registered(self):
        from mace.queue import budget
        entry = (budget._registry(self.env).get("dbs") or {}).get(str(self.db.resolve())) or {}
        return self.wid in (entry.get("workflows") or [])


def _spec(files, rule=RULE, sequence=("SP", "BAND"), **inputs):
    s = {"version": 2, "inputs": {"type": "cif", "magnetic": rule, **inputs}, "sequence": list(sequence),
         "steps": {"SP_1": {"magnetic_choice": {"rule": "all"}}}}
    if files is not None:
        s["inputs"]["files"] = files
    return s


def _branches(rows, material="NiO"):
    return sorted((r for r in rows if r["material_id"] == material and "frame_branch" in r["settings"]),
                  key=lambda r: r["settings"]["frame_branch"])


def _converted(run, mcif, name):
    """What the converter writes for one magnetic CIF with the plan's settings (``mace convert`` of that file
    alone, the plan's cif_conversion_config as its options file)."""
    plan = json.loads(Path(run.plan_file).read_text())
    d = run.tmp / ("conv_" + name)
    (d / "in").mkdir(parents=True)
    shutil.copyfile(mcif, d / "in" / (name + mcif.suffix))
    (d / "in" / "cif2d12_options.json").write_text(json.dumps(plan["cif_conversion_config"]))
    _ok(subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch",
                        "--options_file", str(d / "in" / "cif2d12_options.json"), "--cif_dir", str(d / "in"),
                        "--output_dir", str(d / "out")], env=run.env, capture_output=True, text=True, timeout=600,
                       stdin=subprocess.DEVNULL))
    return next((d / "out").rglob("*.d12")).read_text()


def _same_place(run, path):
    """A file's text with the run's folder and id named; a job script's own checksum line (it sums the paths)
    left out."""
    text = path.read_text().replace(run.wid, "WID").replace(str(run.root), "ROOT")
    return "\n".join(line for line in text.splitlines() if "cksum of the lines above" not in line)


# --- the rule "all": NiO with diamond beside it -----------------------------------------------------------------------

def test_the_sample_fans_out_and_diamond_runs_as_before(tmp_path):
    from mace.magnetic import study
    run = Run(tmp_path)
    run.file("NiO.cif", NIO_CIF)
    run.file("diamond.cif", DIAMOND_CIF)
    run.plan(_spec(["NiO.cif", "diamond.cif"]))
    _ok(run.execute())
    rows = run.rows()
    br = _branches(rows)
    assert [r["settings"]["frame_branch"] for r in br] == [1, 2, 3]
    assert [r["settings"]["magnetic"]["id"] for r in br] == IDS
    scratch = set()
    for i, r in enumerate(br, 1):
        job = f"NiO_sp_f{i}"
        folder = run.step / job
        assert {p.name for p in folder.iterdir()} >= {f"{job}.d12", f"{job}.sh", "magnetic_ordering.json",
                                                      ".workflow_metadata.json"}
        meta = json.loads((folder / ".workflow_metadata.json").read_text())
        assert sorted(meta) == ["calc_id", "calc_type", "material_id", "step_num", "workflow_id"]
        assert meta["material_id"] == "NiO" and meta["calc_id"] == r["calc_id"]
        assert r["output_file"].endswith(f"{job}.out") and r["input_file"] == str(folder / f"{job}.d12")
        script = (folder / f"{job}.sh").read_text()
        line = next(x for x in script.splitlines() if "export scratch=" in x)
        assert line.rstrip().endswith(f"/step_001_SP/{job}"), line
        scratch.add(line)
        found = study.find(folder / f"{job}.d12")
        assert found is not None and found[1]["id"] == IDS[i - 1] and found[0]["material"] == "NiO"
        mcif = run.step / "NiO" / IDS[i - 1] / "NiO.mcif"
        assert (folder / f"{job}.d12").read_text() == _converted(run, mcif, job)
    assert len(scratch) == 3                                    # three branches, three scratch folders
    listed = json.loads((run.step / "NiO" / "magnetic_orderings.json").read_text())
    assert [o["id"] for o in listed["orderings"]] == IDS and listed["material"] == "NiO"
    assert not any(r["material_id"] == "NiO" and "frame_branch" not in r["settings"] for r in rows)
    dia = [r for r in rows if r["material_id"] == "diamond"]
    assert len(dia) == 1 and "frame_branch" not in dia[0]["settings"] and "magnetic" not in dia[0]["settings"]
    assert not (run.step / "diamond" / "magnetic_ordering.json").exists()
    assert run.sbatch() == 4
    # diamond's deck and job script are those of a workflow of diamond alone
    alone = Run(tmp_path / "alone")
    alone.file("diamond.cif", DIAMOND_CIF)
    alone.plan({"version": 2, "inputs": {"type": "cif", "files": ["diamond.cif"]}, "sequence": ["SP", "BAND"]})
    _ok(alone.execute())
    for f in ("diamond.d12", "diamond.sh"):
        assert _same_place(run, run.step / "diamond" / f) == _same_place(alone, alone.step / "diamond" / f), f


def test_nio_alone_makes_three_rows_and_nothing_flat(tmp_path):
    run = Run(tmp_path)
    run.file("NiO.cif", NIO_CIF)
    run.plan(_spec(["NiO.cif"]))
    _ok(run.execute())
    rows = run.rows()
    assert len(rows) == 3 and len(_branches(rows)) == 3
    assert run.sbatch() == 3
    assert not list(run.step.glob("*.d12"))                     # no deck in the step folder itself
    assert run.registered()                                     # the plan's job cap registered for the workflow
    # a second --execute: no new row, no new submission, the study file's bytes unchanged
    study_bytes = (run.step / "NiO" / "magnetic_orderings.json").read_bytes()
    _ok(run.execute())
    assert len(run.rows()) == 3 and run.sbatch() == 3
    assert (run.step / "NiO" / "magnetic_orderings.json").read_bytes() == study_bytes
    # one branch's row and folder gone: exactly that one is made again
    gone = _branches(rows)[1]
    con = sqlite3.connect(str(run.db))
    con.execute("DELETE FROM calculations WHERE calc_id = ?", (gone["calc_id"],))
    con.commit()
    con.close()
    shutil.rmtree(run.step / "NiO_sp_f2")
    _ok(run.execute())
    again = _branches(run.rows())
    assert [r["settings"]["frame_branch"] for r in again] == [1, 2, 3] and run.sbatch() == 4
    assert (run.step / "NiO_sp_f2" / "NiO_sp_f2.d12").is_file()


def test_a_second_execute_makes_nothing_for_a_plain_structure_beside_the_orderings(tmp_path):
    run = Run(tmp_path)
    run.file("NiO.cif", NIO_CIF)
    run.file("diamond.cif", DIAMOND_CIF)
    run.plan(_spec(["NiO.cif", "diamond.cif"]))
    _ok(run.execute())
    _ok(run.execute())
    rows = run.rows()
    assert len(rows) == 4 and run.sbatch() == 4
    assert len([r for r in rows if r["material_id"] == "diamond"]) == 1


def test_two_structure_files_of_one_name_fan_out_under_their_run_names(tmp_path):
    run = Run(tmp_path)
    run.file("rocksalt/NiO.cif", NIO_CIF)
    run.file("highP/NiO.cif", NIO_CIF.replace("4.17", "3.95"))
    run.plan(_spec(["rocksalt/NiO.cif", "highP/NiO.cif"]))
    _ok(run.execute())
    rows = run.rows()
    for name in ("NiO_highP", "NiO_rocksalt"):
        assert [r["settings"]["frame_branch"] for r in _branches(rows, name)] == [1, 2, 3]
        assert all((run.step / f"{name}_sp_f{i}" / f"{name}_sp_f{i}.d12").is_file() for i in (1, 2, 3))
        assert json.loads((run.step / name / "magnetic_orderings.json").read_text())["material"] == name
    assert len(rows) == 6 and run.sbatch() == 6


def test_one_ordering_runs_unbranched(tmp_path):
    from mace.magnetic import study
    run = Run(tmp_path)
    run.file("NiO.cif", NIO_CIF)
    spec = _spec(["NiO.cif"], rule={"order": "ferromagnetic"})
    spec["steps"] = {}
    run.plan(spec)
    _ok(run.execute())
    rows = run.rows()
    assert len(rows) == 1 and "frame_branch" not in rows[0]["settings"]
    assert rows[0]["settings"]["magnetic"]["id"] == "FM"
    deck = run.step / "NiO" / "NiO.d12"
    assert deck.is_file() and study.find(deck)[1]["id"] == "FM"


def _written_study(folder, name="NiO"):
    from mace.magnetic import cli, study
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    req = study.Request(order="antiferromagnetic", cell="2x", pick="first:1", with_fm=True)
    st = study.plan(cli.read_structure(folder / "NiO.cif"), req, code="crystal", source=folder / "NiO.cif")
    study.write(st, study.pick(st), folder, name=name)
    return folder / name / study.STUDY_FILE


def test_a_spec_of_studies_alone_fans_out_from_the_copied_studies(tmp_path):
    run = Run(tmp_path)
    a = _written_study(run.root / "A")
    b = _written_study(run.root / "B")
    run.plan(_spec(None, rule={"studies": [str(a.relative_to(run.root)), str(b.relative_to(run.root))]}))
    _ok(run.execute())
    rows = run.rows()
    for name, src in (("NiO_A", a), ("NiO_B", b)):
        assert [r["settings"]["magnetic"]["id"] for r in _branches(rows, name)] == ["FM", "AFM-1"]
        copied = json.loads((run.step / name / "magnetic_orderings.json").read_text())
        original = json.loads(src.read_text())
        assert copied["material"] == name and copied["study"] == original["study"]
        assert copied["copied_from"] == {"file": str(src.resolve()), "material": "NiO"}
        assert (run.step / name / "FM" / f"{name}.mcif").read_bytes() == (src.parent / "FM" / "NiO.mcif").read_bytes()
    assert len(rows) == 4 and run.sbatch() == 4 and run.registered()


def test_one_studys_listed_files_fan_out_from_the_study_copied_byte_for_byte(tmp_path):
    run = Run(tmp_path)
    src = _written_study(run.root / "made")
    spec = {"version": 2, "inputs": {"type": "cif", "files": ["made/NiO/FM/NiO.mcif", "made/NiO/AFM-1/NiO.mcif"]},
            "sequence": ["SP", "BAND"]}
    run.plan(spec)
    _ok(run.execute())
    rows = run.rows()
    assert [r["settings"]["magnetic"]["id"] for r in _branches(rows)] == ["FM", "AFM-1"] and len(rows) == 2
    assert (run.step / "NiO" / "magnetic_orderings.json").read_bytes() == src.read_bytes()


@pytest.mark.parametrize("array", [False, True], ids=["flat", "array"])
def test_an_unbranched_magnetic_cif_of_a_study_keeps_its_study_link(tmp_path, array):
    from mace.magnetic import study
    run = Run(tmp_path)
    _written_study(run.root / "made")
    run.plan({"version": 2, "inputs": {"type": "cif", "files": ["made/NiO/AFM-1/NiO.mcif"]},
              "sequence": ["SP", "BAND"]})
    _ok(run.execute(*(["--array"] if array else [])))
    (row,) = run.rows()
    assert "magnetic" not in json.loads(Path(run.plan_file).read_text())
    found = study.find(row["input_file"])
    assert found is not None and found[1]["id"] == "AFM-1" and found[1]["carried_from"].endswith("NiO.mcif")


def test_job_arrays_are_refused_before_anything_is_written(tmp_path):
    run = Run(tmp_path)
    run.file("NiO.cif", NIO_CIF)
    run.plan(_spec(["NiO.cif"]))
    p = run.execute("--array")
    assert p.returncode == 1, p.stdout[-3000:] + p.stderr[-3000:]
    assert ("--array: the first step of a workflow with several orderings writes one folder and one job per "
            "ordering, not a job array") in p.stderr
    assert not (run.root / "workflow_outputs" / run.wid).exists() and run.sbatch() == 0


def test_an_unreadable_study_is_refused_before_anything_is_written(tmp_path):
    run = Run(tmp_path)
    a = _written_study(run.root / "A")
    b = _written_study(run.root / "B")
    run.plan(_spec(None, rule={"studies": [str(a.relative_to(run.root)), str(b.relative_to(run.root))]}))
    b.write_text("{not json")
    p = run.execute()
    assert p.returncode == 1, p.stdout[-3000:] + p.stderr[-3000:]
    assert f"NiO_B: {b.resolve()} is not a magnetic study it can read (mace.magnetic-study/1)" in p.stderr
    assert not (run.root / "workflow_outputs" / run.wid).exists() and run.sbatch() == 0


def test_a_plan_without_its_structures_is_refused_as_before(tmp_path):
    """A plan of a CIF start with no CIF: refused with the sentence of the base; with ``plan["magnetic"]`` and no
    structures the same sentence (it holds: nothing to run)."""
    run = Run(tmp_path)
    run.file("NiO.cif", NIO_CIF)
    run.plan(_spec(["NiO.cif"]))
    plan = json.loads(Path(run.plan_file).read_text())
    plan["input_files"]["cif"] = []
    plan["input_directory"] = str(run.root / "empty")
    (run.root / "empty").mkdir()
    for magnetic in ({"request": None, "structures": {}}, None):
        if magnetic is None:
            plan.pop("magnetic")
        else:
            plan["magnetic"] = magnetic
        Path(run.plan_file).write_text(json.dumps(plan))
        p = run.execute()
        assert f"No CIF files found in {run.root / 'empty'}" in p.stdout + p.stderr, p.stdout[-2000:]
        assert run.sbatch() == 0


def test_quantum_espresso_first_step_fans_out_with_its_backends_names(tmp_path):
    from mace.magnetic import study
    run = Run(tmp_path)
    run.file("NiO.cif", NIO_CIF)
    spec = _spec(["NiO.cif"], sequence=("SP",))
    spec["steps"]["SP_1"].update(code="qe", options={"method.functional": "PBE", "method.dispersion": "none"})
    run.plan(spec)
    _ok(run.execute())
    rows = run.rows()
    br = _branches(rows)
    assert [r["settings"]["frame_branch"] for r in br] == [1, 2, 3] and len(rows) == 3
    for i, r in enumerate(br, 1):
        assert r["material_id"] == "NiO"
        inp = Path(r["input_file"])
        assert inp.name == f"NiO_dft_qe_sp_PBE_pdnc04_f{i}.pwi" and inp.parent.name == inp.stem
        assert study.find(inp)[1]["id"] == IDS[i - 1]
    assert run.sbatch() == 3 and run.registered()


# --- a workflow without orderings: the four executor functions without job_name ---------------------------------------

def plain_record(tmp):
    """The first step of a workflow of diamond alone, as ``--execute`` writes it: the job script, the metadata file
    and the row, with the run's folder, the id and the calc id named (``tests/data/mag_golden/workflow/
    plain_first_step.json`` was written so at the base)."""
    run = Run(tmp)
    run.file("diamond.cif", DIAMOND_CIF)
    run.plan({"version": 2, "inputs": {"type": "cif", "files": ["diamond.cif"]}, "sequence": ["SP", "BAND"]})
    _ok(run.execute())
    (row,) = run.rows()
    folder = run.step / "diamond"
    keep = {k: row[k] for k in ("material_id", "calc_type", "status", "input_file", "output_file", "work_dir")}
    keep["settings"] = row["settings"]
    doc = {"script": (folder / "diamond.sh").read_text(),
           "metadata": json.loads((folder / ".workflow_metadata.json").read_text()), "row": keep,
           "files": sorted(p.name for p in folder.iterdir())}
    text = json.dumps(doc, sort_keys=True, indent=1)
    for old, new in ((row["calc_id"], "CALC"), (run.wid, "WID"), (run.wid[len("workflow_"):], "WID"),
                     (str(Path(tmp).resolve()), "TMP"), (str(REPO_ROOT.resolve()), "REPO")):
        text = text.replace(old, new)
    return json.loads(text)


def test_a_plain_workflow_writes_its_job_script_metadata_and_row_as_before(tmp_path):
    want = json.loads((REPO_ROOT / "tests" / "data" / "mag_golden" / "workflow" / "plain_first_step.json")
                      .read_text())
    got = plain_record(tmp_path)
    for doc in (got, want):                 # the script's own checksum line sums its paths, which differ per run
        doc["script"] = "\n".join(x for x in doc["script"].splitlines() if "cksum of the lines above" not in x)
    assert got == want


# --- study.copy: a study under another run name, the whole record kept ----------------------------------------------

def test_a_study_copied_under_a_run_name_keeps_its_whole_record(tmp_path):
    from mace.magnetic import study
    src = _written_study(tmp_path / "A")
    data = json.loads(src.read_text())
    data["a_field_of_a_later_version"] = {"kept": [1, 2]}
    data["orderings"][0]["lock"] = {"nspin": 2, "cycles": 10}
    src.write_text(json.dumps(data, sort_keys=True))
    before = {p: p.read_bytes() for p in src.parent.rglob("*") if p.is_file()}
    dest = study.copy(src, tmp_path / "step", name="NiO_A")
    assert dest == tmp_path / "step" / "NiO_A" / study.STUDY_FILE
    copied = json.loads(dest.read_text())
    assert copied.pop("copied_from") == {"file": str(src.resolve()), "material": "NiO"}
    assert copied.pop("material") == "NiO_A"
    want = json.loads(json.dumps(data))
    want.pop("material")
    for o in want["orderings"]:
        o["structure"] = o["structure"].replace("/NiO.mcif", "/NiO_A.mcif")
    assert copied == want                                      # every field kept, unknown ones included
    for o in data["orderings"]:
        assert (dest.parent / o["structure"].replace("/NiO.mcif", "/NiO_A.mcif")).read_bytes() == \
            (src.parent / o["structure"]).read_bytes()
    assert {p: p.read_bytes() for p in src.parent.rglob("*") if p.is_file()} == before     # the source untouched
    found = study.find(dest.parent / "FM" / "NiO_A.mcif")
    assert found[0]["material"] == "NiO_A" and found[0]["study"] == data["study"] and found[1]["id"] == "FM"
    mark = dest.read_bytes()
    with pytest.raises(study.Exists) as e:
        study.copy(src, tmp_path / "step", name="NiO_A")
    assert str(e.value) == f"{dest} already holds a magnetic study; a copy never writes over it"
    assert dest.read_bytes() == mark
    with pytest.raises(study.Refused):
        study.copy(tmp_path / "nothing.json", tmp_path / "step", name="X")


# --- the branch layout as a fixture for the readers of a step folder --------------------------------------------------

BRANCH_FILES = (".d12", ".mcif", ".json")


def branch_tree(tmp):
    """The first step folder of the sample (NiO, rule "all") as ``--execute`` writes it: every deck, magnetic CIF,
    study file, pointer and metadata file, the id, the calc ids and the run's folder named
    (``tests/data/mag_golden/workflow/branches/`` holds it so)."""
    run = Run(tmp)
    run.file("NiO.cif", NIO_CIF)
    run.plan(_spec(["NiO.cif"]))
    _ok(run.execute())
    ids = {r["calc_id"]: f"CALC_F{r['settings']['frame_branch']}" for r in run.rows()}
    out = {}
    for p in sorted(run.step.rglob("*")):
        if p.is_file() and (p.suffix in BRANCH_FILES or p.name == ".workflow_metadata.json"):
            text = p.read_text()
            for old, new in [*ids.items(), (run.wid, "workflow_WID"), (str(Path(tmp).resolve()), "TMP")]:
                text = text.replace(old, new)
            out[p.relative_to(run.step).as_posix()] = text
    return out


def test_the_branch_fixture_is_what_execute_writes(tmp_path):
    fixture = REPO_ROOT / "tests" / "data" / "mag_golden" / "workflow" / "branches" / "step_001_SP"
    want = {p.relative_to(fixture).as_posix(): p.read_text() for p in sorted(fixture.rglob("*")) if p.is_file()}
    assert branch_tree(tmp_path) == want
