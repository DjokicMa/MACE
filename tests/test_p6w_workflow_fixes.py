"""P6-W (1.1.7): the B17 workflow bugs, ruling 16's second id file, walk-up (c) and the step-folder
suffix rule.

(a) one Fermi reader for every E_F-relative deck (trusted_fermi_au through workflow_fermi; the engine
    hands opt2d3 the workflow's outputs in MACE_WORKFLOW_FERMI_PARENTS);
(b) a DOSS step added at run time for a TRANSPORT with no trustworthy E_F (never twice);
(c) a module step's output recorded on the engine's row (the step folder's metadata), never as a
    material "<material>_<module>";
(d) the spec copy saved with a plan runs again, and older copies are accepted;
(e) the cksum marker covers the database line the tracking manager adds;
(f) one workflow id per plan;
(g) a workflow root is the current folder, the project whose workflow_outputs/ holds it, or the one
    its workflow id names ([workflow] parent_search restores the old search);
(h) a step folder's suffix counts this material's folders only.

No corpus, no SLURM: the suite outputs are decompressed into tmp_path.
"""
import json
import lzma
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import REPO_ROOT


import mace.workflow.engine as engine_mod                       # noqa: E402
from mace.database.materials import MaterialDatabase            # noqa: E402
from mace.workflow.engine import WorkflowEngine                 # noqa: E402

SUITE = REPO_ROOT / "examples" / "suite"
DIA = SUITE / "2-dense-3d" / "diamond"
MACE_CLI = REPO_ROOT / "mace_cli"
WID = "workflow_20260101_000000"
DOSS_EF = -0.07797          # diamond_doss.DOSS.DAT's E_F, Hartree
HBN_SP_EF = -0.23963315     # the shared reader on hBN_sp.out (the deck reader took -0.20706111)
SOD_SP_EF = -0.2966626      # the shared reader on SOD_sp.out (the deck reader took -0.24794333)


def _put(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    dest.write_bytes(lzma.decompress(data) if src.suffix == ".xz" else data)
    return dest


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_WORKFLOW_ID",
                        "MACE_WORKFLOW_FERMI_PARENTS", "MACE_WORKFLOW_PARENT_SEARCH")}
    env.update(MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1", MACE_SITE_CONFIG="none", **extra)
    return env


# ====================================================================== (a) one Fermi reader
def _trusted(out, parents=None, monkeypatch=None):
    from mace.codes.crystal.d3.d3_interactive import trusted_fermi_au
    if parents is None:
        monkeypatch.delenv("MACE_WORKFLOW_FERMI_PARENTS", raising=False)
    else:
        monkeypatch.setenv("MACE_WORKFLOW_FERMI_PARENTS", os.pathsep.join(str(p) for p in parents))
    return trusted_fermi_au(str(out))


def test_trusted_fermi_reads_the_workflow_in_order(tmp_path, monkeypatch):
    # the SP alone in its tree (opt2d3 also reads the BAND/DOSS runs in the folders around it)
    sp = _put(DIA / "SP" / "diamond_sp.out.xz", tmp_path / "run" / "sp" / "diamond_sp.out")
    opt = _put(DIA / "OPT" / "diamond_opt.out.xz", tmp_path / "wf" / "opt" / "diamond_opt.out")
    doss = _put(DIA / "DOSS" / "diamond_doss.out.xz", tmp_path / "wf" / "doss" / "diamond_doss.out")
    _put(DIA / "DOSS" / "diamond_doss.DOSS.DAT.xz", tmp_path / "wf" / "doss" / "diamond_doss.DOSS.DAT")
    # the spin-locked SP prints CRYSTAL's -1.0 placeholder; its DOSS run gives E_F (tier 0 first)
    ef, why = _trusted(sp, [opt, doss], monkeypatch)
    assert ef == pytest.approx(DOSS_EF, abs=1e-5) and "diamond_doss.out (BAND/DOSS)" in why
    # without the workflow's outputs: the placeholder is never a value
    ef, why = _trusted(sp, None, monkeypatch)
    assert ef is None and "SPINLOCK" in why
    ef, _ = _trusted(sp, [opt], monkeypatch)
    assert ef is None                       # diamond's OPT prints no trustworthy E_F either


@pytest.mark.parametrize("rel, expect", [("3-slab-2d/hBN/SP/hBN_sp.out.xz", HBN_SP_EF),
                                         ("1-porous/SOD/SP/SOD_sp.out.xz", SOD_SP_EF)])
def test_trusted_fermi_is_the_shared_readers(tmp_path, monkeypatch, rel, expect):
    from mace.codes.crystal.properties.fermi_level import output_fermi
    out = _put(SUITE / rel, tmp_path / Path(rel).parent / Path(rel).name[:-3])   # a folder of its own
    ef, why = _trusted(out, None, monkeypatch)
    assert ef == pytest.approx(output_fermi(out).value_au, abs=1e-9)
    assert ef == pytest.approx(expect, abs=1e-6) and why == ""


def _opt2d3_transport(root, stem, *extra):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d3", "-i", f"{stem}.out", "-o", "out",
                           "-t", "TRANSPORT", "--transport-k", "standard", *extra],
                          cwd=str(root), env=_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=300)


def _murange(root):
    (deck,) = sorted((root / "out").glob("*.d3"))
    lines = deck.read_text().splitlines()
    return lines[lines.index("MURANGE") + 1]


def test_both_opt2d3_routes_write_the_shared_readers_mu(tmp_path):
    cfg = REPO_ROOT / "mace" / "codes" / "crystal" / "d3" / "example_configs" / "transport_auto_fermi.json"
    mus = []
    for name, extra in (("ni", ("--non-interactive",)), ("cf", ("-c", str(cfg)))):
        root = tmp_path / name
        _put(SUITE / "3-slab-2d" / "hBN" / "SP" / "hBN_sp.out.xz", root / "hBN_sp.out")
        (root / "hBN_sp.f9").write_text("fort9 placeholder\n")
        p = _opt2d3_transport(root, "hBN_sp", *extra)
        assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
        mus.append(_murange(root))
    assert mus[0] == mus[1]
    lo, hi = (float(x) for x in mus[0].split()[:2])     # absolute eV around E_F
    ha = 27.211386245988
    mid = (lo + hi) / 2
    assert abs(mid - HBN_SP_EF * ha) < abs(mid - (-0.20706111) * ha)   # the shared value, not the deck reader's


# ---------------------------------------------------------------------- a workflow in a database
class _WF:
    """One material ("diamond") of one workflow in a real database; opt2d3 replaced by a stub that
    records its environment and writes a deck; submission records a row."""

    def __init__(self, tmp_path, monkeypatch, sequence=("OPT", "SP", "TRANSPORT")):
        self.root = tmp_path / "proj"
        self.base = self.root / "workflow_outputs" / WID
        self.base.mkdir(parents=True)
        self.db = MaterialDatabase(str(self.root / "materials.db"), str(tmp_path / "structures.db"))
        self.db.create_material(material_id="diamond", formula="C", space_group=227, dimensionality="CRYSTAL",
                                source_type="d12", source_file="diamond.d12")
        self.sequence = list(sequence)
        eng = WorkflowEngine.__new__(WorkflowEngine)
        eng.db, eng.base_work_dir = self.db, self.root
        stub = tmp_path / "CRYSTALOptToD3.py"
        stub.write_text("# stub\n")
        eng.script_paths = {"crystal_to_d3": str(stub)}
        eng.get_workflow_output_base = lambda calc: self.base
        steps = {"OPT": 1, "SP": 2, "TRANSPORT": 3, "DOSS": 4}
        eng._get_next_step_number = lambda base, t: steps.get(t, 9)
        eng._get_plan_step_config = lambda wid, t: {}
        eng.get_workflow_sequence = lambda wid: self.sequence
        eng._create_and_submit_d3_calculation = self._submit
        self.eng, self.runs = eng, []
        monkeypatch.delenv("MACE_WORKFLOW_ID", raising=False)
        monkeypatch.setattr(engine_mod.subprocess, "run", self._run)
        self.ids = {}

    def _run(self, cmd, **kw):
        t = cmd[cmd.index("--calc-type") + 1]
        self.runs.append((t, (kw.get("env") or {}).get("MACE_WORKFLOW_FERMI_PARENTS")))
        out = Path(cmd[cmd.index("--output-dir") + 1])
        (out / f"diamond_sp_{t.lower()}.d3").write_text(f"{t}\nEND\n")
        (out / f"diamond_sp_{t.lower()}.f9").write_bytes(b"\0")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def _submit(self, material_id, calc_type, d3_file, final_dir, parent_id):
        cid = self.db.create_calculation(material_id=material_id, calc_type=calc_type, input_file=str(d3_file),
                                         work_dir=str(final_dir), prerequisite_calc_id=parent_id,
                                         settings={"workflow_id": WID})
        self.db.update_calculation_status(cid, "submitted")
        return cid

    def done(self, calc_type, src, name, step, extra=()):
        folder = self.base / f"step_{step:03d}_{calc_type}" / f"diamond_{calc_type.lower()}"
        out = _put(src, folder / name)
        for e in extra:
            _put(e, folder / e.name[:-3])
        cid = self.db.create_calculation(material_id="diamond", calc_type=calc_type, work_dir=str(folder),
                                         settings={"workflow_id": WID})
        self.db.update_calculation_status(cid, "completed", output_file=str(out))
        self.ids[calc_type] = cid
        return out

    def sp_spinlocked(self):
        self.done("OPT", DIA / "OPT" / "diamond_opt.out.xz", "diamond_opt.out", 1)
        sp = self.done("SP", DIA / "SP" / "diamond_sp.out.xz", "diamond_sp.out", 2)
        sp.with_suffix(".f9").write_bytes(b"\0" * 8)
        return sp

    def rows(self, calc_type=None):
        return [r for r in self.db.get_calculations_by_status(material_id="diamond")
                if calc_type is None or r["calc_type"] == calc_type]

    @staticmethod
    def settings(row):
        return json.loads(row.get("settings_json") or "{}")


def test_engine_hands_the_workflows_outputs_to_opt2d3(tmp_path, monkeypatch):
    wf = _WF(tmp_path, monkeypatch)
    wf.sp_spinlocked()
    doss = wf.done("DOSS", DIA / "DOSS" / "diamond_doss.out.xz", "diamond_doss.out", 4,
                   [DIA / "DOSS" / "diamond_doss.DOSS.DAT.xz"])
    cid = wf.eng.generate_d3_calculation_new(wf.ids["SP"], "TRANSPORT")
    assert cid
    (t, parents), = wf.runs
    names = [Path(p).name for p in parents.split(os.pathsep)]
    assert t == "TRANSPORT" and set(names) == {"diamond_doss.out", "diamond_opt.out"}
    s = wf.settings(wf.db.get_calculation(cid))
    assert s["fermi_au"] == pytest.approx(DOSS_EF, abs=1e-5)
    assert s["fermi_source"] == str(doss) and s["fermi_tier"] == 0


# ====================================================================== (b) the added DOSS
def test_transport_without_e_f_adds_one_doss_first(tmp_path, monkeypatch):
    wf = _WF(tmp_path, monkeypatch)
    wf.sp_spinlocked()
    assert wf.eng.generate_d3_calculation_new(wf.ids["SP"], "TRANSPORT") is None
    (doss,) = wf.rows("DOSS")
    assert wf.settings(doss)["inserted_for"] == "TRANSPORT" and wf.settings(doss)["inserted_reason"]
    assert not wf.rows("TRANSPORT")
    assert not (wf.base / "step_003_TRANSPORT").exists()          # no folder left behind
    assert [t for t, _ in wf.runs] == ["DOSS"]
    # while the DOSS runs: nothing new
    assert wf.eng.generate_d3_calculation_new(wf.ids["SP"], "TRANSPORT") is None
    assert len(wf.rows("DOSS")) == 1 and not wf.rows("TRANSPORT") and len(wf.runs) == 1
    st = _status(wf)
    nodes = {n["step"]: n for n in st["materials"][0]["nodes"]}
    assert nodes["TRANSPORT_3"]["state"] == "waiting"
    assert nodes["TRANSPORT_3"]["reason"] == f"waiting for the added DOSS ({doss['calc_id']})"
    assert "DOSS (added for TRANSPORT)" in nodes
    assert [n["step"] for n in st["materials"][0]["nodes"]][-1] == "DOSS (added for TRANSPORT)"
    assert st["state"] != "attention"
    # the DOSS finishes with its DOSS.DAT: TRANSPORT is written from the SP, E_F from the DOSS
    folder = Path(doss["work_dir"])
    out = _put(DIA / "DOSS" / "diamond_doss.out.xz", folder / "diamond_doss.out")
    _put(DIA / "DOSS" / "diamond_doss.DOSS.DAT.xz", folder / "diamond_doss.DOSS.DAT")
    wf.db.update_calculation_status(doss["calc_id"], "completed", output_file=str(out))
    cid = wf.eng.generate_d3_calculation_new(wf.ids["SP"], "TRANSPORT")
    assert cid and wf.settings(wf.db.get_calculation(cid))["fermi_au"] == pytest.approx(DOSS_EF, abs=1e-5)
    assert len(wf.rows("DOSS")) == 1


def test_a_finished_doss_without_e_f_is_never_added_again(tmp_path, monkeypatch):
    wf = _WF(tmp_path, monkeypatch)
    wf.sp_spinlocked()
    wf.eng.generate_d3_calculation_new(wf.ids["SP"], "TRANSPORT")
    (doss,) = wf.rows("DOSS")
    out = _put(DIA / "DOSS" / "diamond_doss.out.xz", Path(doss["work_dir"]) / "diamond_doss.out")
    wf.db.update_calculation_status(doss["calc_id"], "completed", output_file=str(out))      # no .DAT
    wf.eng.generate_d3_calculation_new(wf.ids["SP"], "TRANSPORT")
    # opt2d3 is asked (and refuses: transport_fermi_or_refuse); no second DOSS
    assert [t for t, _ in wf.runs] == ["DOSS", "TRANSPORT"] and len(wf.rows("DOSS")) == 1


def test_a_planned_doss_after_transport_is_waited_for(tmp_path, monkeypatch):
    wf = _WF(tmp_path, monkeypatch, sequence=("OPT", "SP", "TRANSPORT", "DOSS"))
    wf.sp_spinlocked()
    assert wf.eng.generate_d3_calculation_new(wf.ids["SP"], "TRANSPORT") is None
    assert not wf.rows("DOSS") and not wf.rows("TRANSPORT") and not wf.runs


def _status(wf):
    from mace.workflow.status import workflow_status
    cfg = wf.root / "workflow_configs"
    cfg.mkdir(exist_ok=True)
    (cfg / f"workflow_plan_{WID[len('workflow_'):]}.json").write_text(json.dumps({
        "workflow_id": WID, "workflow_sequence": wf.sequence,
        "input_files": {"d12": [str(wf.root / "diamond.d12")]}}))
    return workflow_status(wf.root, WID, squeue=[], use_squeue=False)


# ====================================================================== (c) module rows
MODULES = {"ELASTIC": "ELASTIC/diamond_elastic.out.xz", "EOS": "EOS/diamond_eos.out.xz",
           "QHA": "QHA/diamond_qha.out.xz", "CPHF": "CPHF/diamond_cphf.out.xz"}


def _module_tree(tmp_path, monkeypatch, module, with_row=True, metadata=True):
    from mace.database.populate_completed_jobs import populate_database, scan_for_completed_calculations
    wf = _WF(tmp_path, monkeypatch, sequence=("OPT", module))
    wf.done("OPT", DIA / "OPT" / "diamond_opt.out.xz", "diamond_opt.out", 1)
    folder = wf.base / f"step_002_{module}" / f"diamond_{module.lower()}"
    out = _put(DIA / MODULES[module], folder / Path(MODULES[module]).name[:-3])
    if with_row:
        cid = wf.db.create_calculation(material_id="diamond", calc_type=module, work_dir=str(folder),
                                       settings={"workflow_id": WID})
        wf.db.update_calculation_status(cid, "submitted")
    else:
        cid = None
    if metadata:
        (folder / ".workflow_metadata.json").write_text(json.dumps({
            "workflow_id": WID, "step_num": 2, "calc_type": module, "material_id": "diamond",
            "calc_id": cid or "x", "generated_from": wf.ids["OPT"]}))
    populate_database(scan_for_completed_calculations(wf.base), wf.db)
    return wf, cid, out


@pytest.mark.parametrize("module", sorted(MODULES))
def test_a_module_step_is_recorded_on_its_row(tmp_path, monkeypatch, module):
    wf, cid, out = _module_tree(tmp_path, monkeypatch, module)
    mats = [m["material_id"] for m in wf.db.get_all_materials()]
    assert mats == ["diamond"]
    (row,) = wf.rows(module)
    assert row["calc_id"] == cid and row["status"] == "completed" and row["output_file"] == str(out)
    nodes = _status(wf)["materials"]
    assert [m["material_id"] for m in nodes] == ["diamond"]
    assert _status(wf)["state"] == "completed"


@pytest.mark.parametrize("module", ["ELASTIC", "CPHF"])
def test_the_rebuild_route_gives_one_material(tmp_path, monkeypatch, module):
    # mace analyze --extract-properties --register / the GUI's database build: no engine row
    wf, _, _ = _module_tree(tmp_path, monkeypatch, module, with_row=False)
    assert [m["material_id"] for m in wf.db.get_all_materials()] == ["diamond"]
    (row,) = wf.rows(module)
    assert row["status"] == "completed"


def test_a_folder_without_metadata_is_scanned_as_before(tmp_path, monkeypatch):
    # no .workflow_metadata.json: the material is the file name's (create_material_id_from_file), which stops
    # at the module run word, so diamond_elastic.out is diamond's run
    from mace.database.materials import create_material_id_from_file
    wf, _, out = _module_tree(tmp_path, monkeypatch, "ELASTIC", with_row=False, metadata=False)
    mats = [m["material_id"] for m in wf.db.get_all_materials()]
    assert mats == [create_material_id_from_file(out.name)] == ["diamond"]


# ====================================================================== (d) the spec copy
def _deck_dir(tmp_path):
    d = tmp_path / "decks"
    d.mkdir(parents=True)
    shutil.copy(DIA / "OPT" / "diamond_opt.d12", d / "diamond.d12")
    return d


def _specs():
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    out = [(t, {"template": t}) for t in sorted(WORKFLOW_TEMPLATES)]
    out.append(("sequence", {"sequence": ["OPT", "SP", "BAND"], "execution": {"max_jobs": 3}}))
    out.append(("module", {"sequence": ["OPT", "ELASTIC"]}))
    out.append(("tau", {"sequence": ["OPT", "SP", "TRANSPORT"],
                        "steps": {"TRANSPORT_3": {"overrides": {"relaxation_time": "auto"}}}}))
    return out


def _check_copy(tmp_path, name, extra, monkeypatch):
    from mace.workflow import spec as S
    d = _deck_dir(tmp_path / name)
    raw = {"version": 1, "inputs": {"type": "d12", "files": ["diamond.d12"]}, **extra}
    spec = S.validate_spec(raw, d)
    monkeypatch.chdir(d)
    _, wid, _ = S.build_plan(spec, d, str(d / "materials.db"))
    copy_path = S.spec_dir(d, wid) / "spec.json"
    copy = json.loads(copy_path.read_text())
    again = S.validate_spec(copy, copy_path.parent)
    assert again == {k: v for k, v in spec.items() if k != "_source"}, name
    return copy_path


@pytest.mark.parametrize("name, extra", _specs(), ids=[n for n, _ in _specs()])
def test_the_spec_copy_validates_as_the_original(tmp_path, monkeypatch, name, extra):
    copy = json.loads(_check_copy(tmp_path, name, extra, monkeypatch).read_text())
    assert not ("template" in copy and "sequence" in copy)
    assert None not in copy["execution"].values()


def test_mace_workflow_runs_the_copy_again(tmp_path, monkeypatch):
    copy = _check_copy(tmp_path, "full", {"template": "full_electronic"}, monkeypatch)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", str(copy), "--json"],
                       cwd=str(copy.parent), env=_env(), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]


def test_older_copies_are_accepted_and_mismatches_refused(tmp_path):
    from mace.workflow import spec as S
    d = _deck_dir(tmp_path)
    old = {"version": 1, "label": None, "inputs": {"type": "d12", "files": [str(d / "diamond.d12")]},
           "template": "opt_sp", "sequence": ["OPT", "SP"], "steps": {},
           "execution": {"max_jobs": None, "walltime": None, "auto_progression": True, "job_arrays": None},
           "description": None}
    got = S.validate_spec(old, d)
    assert got["template"] == "opt_sp" and got["sequence"] == ["OPT", "SP"] and got["execution"]["max_jobs"] is None
    with pytest.raises(S.SpecError, match="give template or sequence, not both"):
        S.validate_spec(dict(old, sequence=["OPT", "SP", "BAND"]), d)


# ====================================================================== (e) the cksum marker
def test_the_marker_covers_the_database_line(tmp_path):
    from mace.queue.manager import EnhancedCrystalQueueManager as M
    from mace.submission.job_script_age import MARKER_PREFIX, generated_unmodified, posix_cksum
    d = tmp_path / "w"
    shutil.copytree(DIA / "OPT", d, ignore=shutil.ignore_patterns("*.xz", "*.cif"))
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", "--nosubmit", "diamond_opt.d12"],
                       cwd=str(d), env=_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    script = d / "diamond_opt.sh"
    original = script.read_text()
    M._export_db_path(SimpleNamespace(enable_tracking=True, db_path=str(d / "materials.db")), script)
    text = script.read_text()
    assert 'export MACE_DB_PATH="' in text and text != original
    body, last = text.rstrip("\n").rsplit("\n", 1)
    crc, size = last[len(MARKER_PREFIX):].split()
    assert last.startswith(MARKER_PREFIX) and int(crc) == posix_cksum((body + "\n").encode())
    assert int(size) == len((body + "\n").encode())
    assert generated_unmodified(script)
    # a script with the line inserted the old way (marker not rewritten) still reads as MACE's
    lines = original.split("\n")
    i = next(n for n, ln in enumerate(lines) if ln.startswith("export JOB="))
    lines.insert(i + 1, f'export MACE_DB_PATH="{d / "materials.db"}"')
    old = d / "old.sh"
    old.write_text("\n".join(lines))
    assert generated_unmodified(old)


# ====================================================================== (f) one workflow id
@pytest.mark.parametrize("kind", ["cif", "d12"])
def test_writing_a_plan_reserves_one_id(tmp_path, kind):
    d = tmp_path / "w"
    d.mkdir()
    src = DIA / "OPT" / ("diamond_opt.cif" if kind == "cif" else "diamond_opt.d12")
    shutil.copy(src, d / f"diamond.{kind}")
    (d / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": kind, "files": [f"diamond.{kind}"]},
                                             "template": "opt_sp"}))
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", "spec.json",
                        "--write-plan", "--json"], cwd=str(d), env=_env(), stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    wid = json.loads(p.stdout)["workflow_id"]
    ids = sorted(f.name for f in (d / "workflow_configs" / ".workflow_ids").iterdir())
    assert len(ids) == 1 and wid in ids[0], ids


# ====================================================================== (g) walk-up (c)
def _markers(folder, names=("workflow_outputs", "workflow_scripts", "workflow_configs")):
    for n in names:
        (folder / n).mkdir(parents=True, exist_ok=True)


def _detect(cwd, monkeypatch, **env):
    from mace.queue.manager import EnhancedCrystalQueueManager as M
    cwd.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(cwd)
    for k in ("MACE_WORKFLOW_ID", "MACE_WORKFLOW_PARENT_SEARCH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MACE_SITE_CONFIG", env.pop("site", "none"))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    ns = SimpleNamespace(organize_outputs=False, d12_dir=cwd)
    return M._detect_workflow_context(ns), ns


def test_a_folder_above_with_workflow_folders_is_not_a_root(tmp_path, monkeypatch):
    old = tmp_path / "old"
    _markers(old)
    work = old / "proj" / "sub" / "work"
    assert _detect(work, monkeypatch)[0] is False
    assert _detect(work, monkeypatch, MACE_WORKFLOW_PARENT_SEARCH="1")[0] is True
    site = tmp_path / "site.toml"
    site.write_text("[workflow]\nparent_search = true\n")
    assert _detect(work, monkeypatch, site=str(site))[0] is True
    assert _detect(work, monkeypatch, site=str(site), MACE_WORKFLOW_PARENT_SEARCH="0")[0] is False


def test_the_project_folder_its_outputs_and_its_id_are_roots(tmp_path, monkeypatch, capsys):
    clean = tmp_path / "clean" / "work"
    _markers(clean)
    ok, ns = _detect(clean, monkeypatch)
    assert ok and ns.workflow_root == clean and "(its project folder)" in capsys.readouterr().out
    root = tmp_path / "root"
    _markers(root)
    step = root / "workflow_outputs" / "workflow_x" / "step_001_OPT" / "diamond"
    ok, ns = _detect(step, monkeypatch)
    assert ok and ns.workflow_root == root and "(inside its workflow_outputs)" in capsys.readouterr().out
    two = tmp_path / "two"
    _markers(two, ("workflow_outputs", "workflow_scripts"))
    assert _detect(two, monkeypatch)[0] is False
    old = tmp_path / "old"
    _markers(old)
    (old / "workflow_outputs" / "workflow_y").mkdir()
    ok, ns = _detect(old / "proj" / "sub" / "work", monkeypatch, MACE_WORKFLOW_ID="workflow_y")
    assert ok and ns.workflow_root == old and "(its workflow ID)" in capsys.readouterr().out


def test_a_new_folder_in_an_old_project_submits_in_place(tmp_path, monkeypatch):
    from mace.queue.manager import EnhancedCrystalQueueManager as M
    old = tmp_path / "old"
    _markers(old)
    new = old / "proj" / "new"
    ok, ns = _detect(new, monkeypatch)
    ns.is_workflow_context = ok
    (new / "diamond.d12").write_text("x\n")
    assert M.create_calculation_folder(ns, "diamond", "OPT", source_file=new / "diamond.d12") == new


# ====================================================================== (h) the folder suffix
def _suffix(tmp_path, core, calc, folders, meta=None):
    eng = WorkflowEngine.__new__(WorkflowEngine)
    base = tmp_path / "wf"
    for f in folders:
        (base / f).mkdir(parents=True, exist_ok=True)
    for f, mid in (meta or {}).items():
        (base / f / ".workflow_metadata.json").write_text(json.dumps({"material_id": mid}))
    return eng.get_next_calc_suffix(core, calc, base)


def test_the_suffix_counts_this_materials_folders(tmp_path):
    assert _suffix(tmp_path / "a", "1_dia", "SP", ["step_002_SP/1_dia3_sp"]) == "_sp"
    assert _suffix(tmp_path / "b", "1", "BAND", ["step_003_BAND/11_dia_band"]) == "_band"
    assert _suffix(tmp_path / "c", "1_dia", "BAND", ["step_003_BAND/11_dia_band"]) == "_band"
    assert _suffix(tmp_path / "d", "1_dia", "SP", ["step_002_SP/1_dia_sp"]) == "_sp2"
    assert _suffix(tmp_path / "e", "1_dia", "SP", ["step_002_SP/1_dia_sp"], {"step_002_SP/1_dia_sp": "1_dia3"}) \
        == "_sp"
