"""Adapters for tests/data/listed_changes/P6-W-*.json (P6-W, W11c: B17, A8, B18, ruling 16, fifteenth
round Q1, eleventh round Q2).

Each builds its files in a fresh temporary directory from the example suite and removes it:
`transport_fermi` asks trusted_fermi_au; `transport_step` drives the engine's TRANSPORT generation with
opt2d3 replaced by a stub; `callback_rows` runs the shared scan and database fill on a module step's
folder; `respec` writes a plan and validates its spec copy; `marker_matches` adds the database line to a
job script; `id_files` writes a plan; `workflow_root` asks the queue manager for its workflow root;
`calc_suffix` asks the engine for a step folder's suffix.
"""
import json
import lzma
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"
DIA = SUITE / "2-dense-3d" / "diamond"
WID = "workflow_20260101_000000"


def _put(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    dest.write_bytes(lzma.decompress(data) if src.suffix == ".xz" else data)
    return dest


@contextmanager
def _env(**values):
    """os.environ with ``values`` (None removes a variable), restored afterwards."""
    saved = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


# ------------------------------------------------------------------ P6-W-fermi-source
def transport_fermi(text):
    """text: lines "<role> <suite path>", role "run" (the output the deck is written from) or "parent"
    (an earlier output of the workflow), each copied into its own folder; a DOSS.DAT/BAND.DAT line goes
    beside the output before it. Returns trusted_fermi_au's value (Hartree, 8 decimals) and note."""
    from mace.codes.crystal.d3.d3_interactive import trusted_fermi_au
    with tempfile.TemporaryDirectory() as tmp:
        root, run, parents, last = Path(tmp), None, [], None
        for n, line in enumerate(ln.split() for ln in text.strip().splitlines()):
            role, rel = line
            src = SUITE / rel
            name = src.name[:-3] if src.suffix == ".xz" else src.name
            if role == "dat":
                _put(src, last.parent / name)
                continue
            last = _put(src, root / f"f{n}" / name)
            if role == "run":
                run = last
            else:
                parents.append(str(last))
        with _env(MACE_WORKFLOW_FERMI_PARENTS=os.pathsep.join(parents) or None):
            ef, note = trusted_fermi_au(str(run))
        return {"value_au": None if ef is None else round(ef, 8), "note": note}


# ------------------------------------------------------------------ P6-W-doss-insert
class _Flow:
    """diamond's OPT and spin-locked SP in one workflow of a real database; opt2d3 is a stub."""

    def __init__(self, root: Path, sequence):
        from mace.database.materials import MaterialDatabase
        from mace.workflow.engine import WorkflowEngine
        self.base = root / "proj" / "workflow_outputs" / WID
        self.base.mkdir(parents=True)
        self.db = MaterialDatabase(str(root / "proj" / "materials.db"), str(root / "structures.db"))
        self.db.create_material(material_id="diamond", formula="C", space_group=227, dimensionality="CRYSTAL",
                                source_type="d12", source_file="diamond.d12")
        eng = WorkflowEngine.__new__(WorkflowEngine)
        eng.db, eng.base_work_dir = self.db, root / "proj"
        stub = root / "CRYSTALOptToD3.py"
        stub.write_text("# stub\n")
        eng.script_paths = {"crystal_to_d3": str(stub)}
        eng.get_workflow_output_base = lambda calc: self.base
        eng._get_next_step_number = lambda base, t: {"TRANSPORT": 3, "DOSS": 4}.get(t, 9)
        eng._get_plan_step_config = lambda wid, t: {}
        eng.get_workflow_sequence = lambda wid: list(sequence)
        eng._create_and_submit_d3_calculation = self._submit
        self.eng, self.runs = eng, []
        self.done("OPT", DIA / "OPT" / "diamond_opt.out.xz", 1)
        sp = self.done("SP", DIA / "SP" / "diamond_sp.out.xz", 2)
        sp.with_suffix(".f9").write_bytes(b"\0" * 8)

    def _run(self, cmd, **kw):
        t = cmd[cmd.index("--calc-type") + 1]
        self.runs.append(t)
        out = Path(cmd[cmd.index("--output-dir") + 1])
        (out / f"diamond_sp_{t.lower()}.d3").write_text(f"{t}\nEND\n")
        (out / f"diamond_sp_{t.lower()}.f9").write_bytes(b"\0")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def _submit(self, material_id, calc_type, d3_file, final_dir, parent_id):
        cid = self.db.create_calculation(material_id=material_id, calc_type=calc_type, input_file=str(d3_file),
                                         work_dir=str(final_dir), settings={"workflow_id": WID})
        self.db.update_calculation_status(cid, "submitted")
        return cid

    def done(self, calc_type, src, step):
        folder = self.base / f"step_{step:03d}_{calc_type}" / f"diamond_{calc_type.lower()}"
        out = _put(src, folder / src.name[:-3])
        cid = self.db.create_calculation(material_id="diamond", calc_type=calc_type, work_dir=str(folder),
                                         settings={"workflow_id": WID})
        self.db.update_calculation_status(cid, "completed", output_file=str(out))
        setattr(self, calc_type.lower(), cid)
        return out

    def transport(self):
        with mock.patch("mace.workflow.engine.subprocess.run", self._run), _env(MACE_WORKFLOW_ID=None):
            return self.eng.generate_d3_calculation_new(self.sp, "TRANSPORT")

    def rows(self, t):
        return [r for r in self.db.get_calculations_by_status(material_id="diamond") if r["calc_type"] == t]


def transport_step(text):
    """text: "<sequence> | <events>"; events "transport" (generate the TRANSPORT from the SP),
    "doss-done" / "doss-done-dat" (the added DOSS finishes without / with its DOSS.DAT). Returns the
    rows' types after each event (sorted, without the OPT and SP), opt2d3's runs, whether the TRANSPORT
    folder exists, and the added DOSS's inserted_for."""
    seq, _, events = text.partition("|")
    out = []
    with tempfile.TemporaryDirectory() as tmp, _cwd(tmp):
        f = _Flow(Path(tmp), seq.split())
        for ev in events.split():
            if ev == "transport":
                f.transport()
            else:
                (row,) = f.rows("DOSS")
                folder = Path(row["work_dir"])
                o = _put(DIA / "DOSS" / "diamond_doss.out.xz", folder / "diamond_doss.out")
                if ev == "doss-done-dat":
                    _put(DIA / "DOSS" / "diamond_doss.DOSS.DAT.xz", folder / "diamond_doss.DOSS.DAT")
                f.db.update_calculation_status(row["calc_id"], "completed", output_file=str(o))
            rows = sorted(r["calc_type"] for r in f.db.get_calculations_by_status(material_id="diamond")
                          if r["calc_type"] not in ("OPT", "SP"))
            out.append(rows)
        doss = f.rows("DOSS")
        inserted = json.loads(doss[0].get("settings_json") or "{}").get("inserted_for") if doss else None
        return {"rows": out, "opt2d3": f.runs, "inserted_for": inserted,
                "transport_folder_left": (f.base / "step_003_TRANSPORT").exists() and not f.rows("TRANSPORT")}


# ------------------------------------------------------------------ P6-W-module-rows
MODULES = {"ELASTIC": "ELASTIC/diamond_elastic.out.xz", "EOS": "EOS/diamond_eos.out.xz",
           "QHA": "QHA/diamond_qha.out.xz", "CPHF": "CPHF/diamond_cphf.out.xz"}


def callback_rows(text):
    """text: "<module> row|rebuild": the module step's folder (engine metadata) with the engine's row
    (the job's callback) or without one (a database rebuilt from the outputs) is scanned and filled in.
    Returns the materials and the module's rows (status)."""
    from mace.database.materials import MaterialDatabase
    from mace.database.populate_completed_jobs import populate_database, scan_for_completed_calculations
    module, route = text.split()
    with tempfile.TemporaryDirectory() as tmp, _cwd(tmp):
        root = Path(tmp)
        base = root / "workflow_outputs" / WID
        db = MaterialDatabase(str(root / "materials.db"), str(root / "structures.db"))
        db.create_material(material_id="diamond", formula="C", space_group=227, dimensionality="CRYSTAL",
                           source_type="d12", source_file="diamond.d12")
        opt = _put(DIA / "OPT" / "diamond_opt.out.xz", base / "step_001_OPT" / "diamond_opt" / "diamond_opt.out")
        cid = db.create_calculation(material_id="diamond", calc_type="OPT", work_dir=str(opt.parent),
                                    settings={"workflow_id": WID})
        db.update_calculation_status(cid, "completed", output_file=str(opt))
        folder = base / f"step_002_{module}" / f"diamond_{module.lower()}"
        _put(DIA / MODULES[module], folder / Path(MODULES[module]).name[:-3])
        mid = None
        if route == "row":
            mid = db.create_calculation(material_id="diamond", calc_type=module, work_dir=str(folder),
                                        settings={"workflow_id": WID})
            db.update_calculation_status(mid, "submitted")
        (folder / ".workflow_metadata.json").write_text(json.dumps({
            "workflow_id": WID, "step_num": 2, "calc_type": module, "material_id": "diamond",
            "calc_id": mid or "c", "generated_from": cid}))
        populate_database(scan_for_completed_calculations(base), db)
        rows = [(r["material_id"], r["calc_type"], r["status"]) for r in db.get_all_calculations()
                if r["calc_type"] != "OPT"]
        return {"materials": sorted(m["material_id"] for m in db.get_all_materials()), "rows": sorted(rows)}


# ------------------------------------------------------------------ P6-W-spec-copy
def respec(text):
    """text: a spec's JSON without its inputs (a d12 start from the suite's diamond OPT deck). Writes
    the plan; returns whether `validate_spec` reads the saved copy as the original (or the error)."""
    from mace.workflow import spec as S
    extra = json.loads(text)
    with tempfile.TemporaryDirectory() as tmp, _cwd(tmp):
        d = Path(tmp)
        shutil.copy(DIA / "OPT" / "diamond_opt.d12", d / "diamond.d12")
        raw = {"version": 1, "inputs": {"type": "d12", "files": ["diamond.d12"]}, **extra}
        spec = S.validate_spec(raw, d)
        _, wid, _ = S.build_plan(spec, d, str(d / "materials.db"))
        copy = json.loads((S.spec_dir(d, wid) / "spec.json").read_text())
        try:
            again = S.validate_spec(copy, d)
        except S.SpecError as e:
            return {"runs_again": False, "error": str(e)}
        return {"runs_again": again == {k: v for k, v in spec.items() if k != "_source"}, "error": None}


# ------------------------------------------------------------------ P6-W-cksum
def marker_matches(text, edited=None):
    """text: the job script's lines (a MACE marker line is computed for them and appended); edited:
    [old, new], a hand edit of the written script. The tracking manager adds its database line; returns
    whether the marker matches the script as written and whether MACE still reads it as its own."""
    from mace.queue.manager import EnhancedCrystalQueueManager as M
    from mace.submission.job_script_age import MARKER_PREFIX, generated_unmodified, posix_cksum
    body = text.strip() + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "job.sh"
        script.write_text(body + f"{MARKER_PREFIX}{posix_cksum(body.encode())} {len(body.encode())}\n")
        if edited:
            script.write_text(script.read_text().replace(*edited))
        M._export_db_path(SimpleNamespace(enable_tracking=True, db_path=str(Path(tmp) / "materials.db")), script)
        written = script.read_text()
        above, last = written.rstrip("\n").rsplit("\n", 1)
        above = (above + "\n").encode()
        return {"db_line": 'export MACE_DB_PATH="' in written,
                "marker_matches": last == f"{MARKER_PREFIX}{posix_cksum(above)} {len(above)}",
                "generated_unmodified": generated_unmodified(script)}


# ------------------------------------------------------------------ P6-W-workflow-ids
def id_files(text):
    """text: "cif" or "d12" (the suite's diamond OPT input, template opt_sp). Writes the plan; returns
    the number of reservations in workflow_configs/.workflow_ids/."""
    from mace.workflow import spec as S
    kind = text.strip()
    with tempfile.TemporaryDirectory() as tmp, _cwd(tmp):
        d = Path(tmp)
        shutil.copy(DIA / "OPT" / f"diamond_opt.{kind}", d / f"diamond.{kind}")
        spec = S.validate_spec({"version": 1, "inputs": {"type": kind, "files": [f"diamond.{kind}"]},
                                "template": "opt_sp"}, d)
        S.build_plan(spec, d, str(d / "materials.db"))
        return {"workflow_ids": len(list((d / "workflow_configs" / ".workflow_ids").iterdir()))}


# ------------------------------------------------------------------ P6-W-walkup
def workflow_root(text):
    """text: lines "<folder> <marker>..." (folders made with those workflow folders), then
    "cwd <folder>" and optional "env NAME=VALUE" / "site <toml line>" lines. Returns whether the queue
    manager is in a workflow context and its root (relative)."""
    from mace.queue.manager import EnhancedCrystalQueueManager as M
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        env = {"MACE_WORKFLOW_ID": None, "MACE_WORKFLOW_PARENT_SEARCH": None, "MACE_SITE_CONFIG": "none"}
        site, cwd = [], root
        for line in text.strip().splitlines():
            key, _, rest = line.partition(" ")
            if key == "cwd":
                cwd = root / rest
            elif key == "env":
                k, _, v = rest.partition("=")
                env[k] = v
            elif key == "site":
                site.append(rest)
            else:
                for m in rest.split():
                    (root / key / m).mkdir(parents=True, exist_ok=True)
        if site:
            (root / "site.toml").write_text("\n".join(site) + "\n")
            env["MACE_SITE_CONFIG"] = str(root / "site.toml")
        cwd.mkdir(parents=True, exist_ok=True)
        with _env(**env), _cwd(cwd):
            ns = SimpleNamespace(organize_outputs=False, d12_dir=cwd)
            with mock.patch("builtins.print"):
                ok = M._detect_workflow_context(ns)
        wr = getattr(ns, "workflow_root", None)
        return {"workflow": ok, "root": None if wr is None else (str(Path(wr).relative_to(root)) or ".")}


# ------------------------------------------------------------------ P6-W-calc-suffix
def calc_suffix(text):
    """text: "<core> <calc type>" then one step folder per line ("step_002_SP/1_dia_sp", optionally
    "=<material id>" for its .workflow_metadata.json). Returns get_next_calc_suffix's answer."""
    from mace.workflow.engine import WorkflowEngine
    first, *folders = text.strip().splitlines()
    core, calc = first.split()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for f in folders:
            name, _, mid = f.partition("=")
            (base / name).mkdir(parents=True, exist_ok=True)
            if mid:
                (base / name / ".workflow_metadata.json").write_text(json.dumps({"material_id": mid}))
        return WorkflowEngine.__new__(WorkflowEngine).get_next_calc_suffix(core, calc, base)
