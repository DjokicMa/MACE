"""The MCP tools of every code: the same options, defaults, refusals and results as the GUI and the CLI.

``setup_code_options``, ``setup_code_preview`` and ``setup_code_write`` set up Quantum ESPRESSO and LAMMPS inputs
through the GUI Setup's own path (``mace.gui.code_setup``: the same selection, values, refusals and
``mace convert --code`` command); ``outputs_scan``, ``output_summary`` and ``output_properties`` read every code's
outputs (``mace.codes.outputs.scan``, the code's ``facts`` and ``extract``); ``properties_thermo`` is the GUI's
Thermo view (``properties_routes.thermo_view``); ``job_submit`` submits any code's inputs through the configured
scheduler and protects every code's finished results.

Every tool call goes through the real server (``mace_cli mcp`` over stdio, ``test_mcp_server.Client``); the schema
and parity checks call the tool functions in this process. Real outputs: QE's committed pw.x fixtures
(``tests/data/qe``, staged with ``test_codes_qe_read.stage``), LAMMPS's committed runs (``tests/data/lammps``,
``test_codes_lammps_read.assemble``) and the CRYSTAL23 outputs of ``examples/gui/outputs``.
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_codes_lammps_read import assemble
from test_codes_qe_read import stage
from test_codes_qe_write import write_upfs
from test_mcp_server import Client

from mace import codes

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
EXAMPLES = REPO_ROOT / "examples" / "gui" / "outputs"
CIFS = {"diamond": SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif",
        "hBN": SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif",
        "polyacetylene": SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif",
        "EC": SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"}
INPUT_SUFFIX = {"qe": ".pwi", "lammps": ".lmp"}
PSEUDO_TARBALL = REPO_ROOT / "tests" / "data" / "qe" / "pseudo_tarball"
GOLDEN_QE = REPO_ROOT / "tests" / "data" / "qe" / "golden_inputs"
TEST_FAMILY = "testdojo-nc-sr-pbe-9.9"          # tests/data/qe/pseudo_tarball/testdojo-nc-sr-pbe-9.9.json "family"
TIMEOUT = 300
# every job scheduler's tools: none is on the PATH of a local-queue case (a cluster node may have SLURM's qsub and
# qstat wrappers in /usr/bin, as MSU HPCC's dev nodes do; tests/test_scheduler_local.py SCHEDULER_TOOLS)
SCHEDULER_TOOLS = ("sbatch", "squeue", "scontrol", "scancel", "sacct", "sinfo", "srun", "salloc", "qsub", "qstat",
                   "qdel", "bsub", "bjobs")


def _ase():
    pytest.importorskip("ase", reason="mace convert and GUI Setup read CIF files with ASE")
    pytest.importorskip("spglib", reason="mace convert and GUI Setup read CIF files with spglib")


def _base_env(tmp_path):
    """What the server and the CLI children share: an empty site file, File History in ``tmp_path``, this test
    process's QE pseudopotential root (tests/conftest.py), no dev fakes."""
    site = tmp_path / "site.toml"
    if not site.exists():
        site.write_text("", encoding="utf-8")
    (tmp_path / "home").mkdir(exist_ok=True)
    return {"MACE_SITE_CONFIG": str(site), "MACE_GUI_HISTORY_DIR": str(tmp_path / "history"),
            "MACE_QE_PSEUDO_ROOT": os.environ["MACE_QE_PSEUDO_ROOT"], "MACE_NO_BANNER": "1",
            "MACE_SITE_GROUP_CONFIG": "none", "MACE_MODULES_NO_PROFILE": "1", "MACE_DEV_FAKE_CODES": "0",
            "HOME": str(tmp_path / "home"), "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            "XDG_CACHE_HOME": str(tmp_path / "cache"), "XDG_STATE_HOME": str(tmp_path / "state")}


def _cli_env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}
    env.update(_base_env(tmp_path), MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    env.update(extra)
    return env


def _mace(env, *args, cwd):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=TIMEOUT)


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "root"
    r.mkdir()
    return r


@pytest.fixture
def server(root, tmp_path):
    c = Client(root, "--transport", "builtin", env=_base_env(tmp_path))
    c.initialize()
    yield c
    assert c.close() == 0


def _ok(r):
    assert not r["isError"], r["content"][0]["text"]
    return r["structuredContent"]


def _error(r):
    assert r["isError"], r
    return r["content"][0]["text"]


def _listing(folder):
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*"))


def _cli_written(tmp_path, code, cif, *flags):
    """``mace convert --code <code> --batch <cif> <flags>`` in a folder of its own: (process, {name: text})."""
    work = tmp_path / ("cli-%s-%s" % (code, cif.stem))
    work.mkdir()
    shutil.copyfile(cif, work / cif.name)
    p = _mace(_cli_env(tmp_path), "convert", "--code", code, "--batch", cif.name, *flags, cwd=work)
    return p, {f.name: f.read_text(encoding="utf-8") for f in sorted(work.iterdir()) if f.name != cif.name}


# --- 1. setup_code_preview: the CLI's input -------------------------------------------------------------------------

# every calculation on a 3D, 2D, 1D and 0D structure: QE and LAMMPS write all four ("we should support whatever QE
# actually supports", Marcus Djokic, 2026-11-14: a molecule in a Martyna-Tuckerman box)
WRITES = [("qe", "diamond"), ("qe", "hBN"), ("qe", "polyacetylene"), ("qe", "EC"),
          ("lammps", "diamond"), ("lammps", "hBN"), ("lammps", "polyacetylene"), ("lammps", "EC")]


@pytest.mark.parametrize("code,name", WRITES)
def test_setup_code_preview_is_the_cli_input(code, name, server, root, tmp_path):
    _ase()
    cif = CIFS[name]
    shutil.copyfile(cif, root / cif.name)
    before = _listing(root)
    sc = _ok(server.call("setup_code_preview", {"code": code, "structure": cif.name, "calc_type": "OPT"}))
    assert _listing(root) == before                       # a preview writes nothing in the served folder
    p, written = _cli_written(tmp_path, code, cif, "--calc-type", "OPT")
    assert p.returncode == 0, p.stdout + p.stderr
    (inp,) = [n for n in written if n.endswith(INPUT_SUFFIX[code])]
    assert sc["input"] == inp
    assert sc["text"] == written[inp]
    assert sc["command"] == "mace convert --code %s --batch %s%s --calc-type OPT" % (
        code, cif.name, " --magnetic-order not-set" if code == "qe" else "")
    assert sc["code"] == code and sc["calc_type"] == "OPT"
    # the settings the input was written with, each with its origin (the GUI form's defaults)
    assert sc["settings"] and all({"key", "value", "origin"} <= set(s) for s in sc["settings"])


def test_setup_code_preview_refuses_as_the_cli(server, root, tmp_path):
    _ase()
    for cif in (CIFS["diamond"], CIFS["EC"]):
        shutil.copyfile(cif, root / cif.name)
    # a value outside its constraints: the reason the CLI prints for the same flag
    text = _error(server.call("setup_code_preview", {"code": "qe", "structure": "diamond_opt.cif",
                                                     "calc_type": "OPT", "values": {"qe_ecutwfc": -5}}))
    p, _ = _cli_written(tmp_path, "qe", CIFS["diamond"], "--calc-type", "OPT", "--qe-ecutwfc", "-5")
    assert p.returncode != 0 and text.strip() and text.strip() in (p.stdout + p.stderr), (text, p.stdout, p.stderr)
    # Makov-Payne on a neutral crystal (pw.x's term for a charged cell or a molecule): the CLI's refusal
    text = _error(server.call("setup_code_preview", {"code": "qe", "structure": "diamond_opt.cif", "calc_type": "OPT",
                                                     "values": {"qe_assume_isolated": "makov-payne"}}))
    (tmp_path / "mp").mkdir()
    p, written = _cli_written(tmp_path / "mp", "qe", CIFS["diamond"], "--calc-type", "OPT", "--qe-assume-isolated",
                              "makov-payne")
    assert not written and text.strip() and text.strip() in (p.stdout + p.stderr), (text, p.stdout, p.stderr)
    # an option the code does not have: the MCP schema's own answer, naming the known options
    text = _error(server.call("setup_code_preview", {"code": "qe", "structure": "diamond_opt.cif",
                                                     "calc_type": "OPT", "values": {"no_such_option": 1}}))
    assert "unknown argument no_such_option" in text and "qe_ecutwfc" in text
    # CRYSTAL keeps its own deck tools
    text = _error(server.call("setup_code_preview", {"code": "crystal", "structure": "diamond_opt.cif",
                                                     "calc_type": "OPT"}))
    assert "CRYSTAL decks: use setup_d12_preview / setup_d3_preview" in text


def test_setup_code_preview_takes_site_labels_as_the_cli(server, root, tmp_path):
    """QE's starting magnetization keyed by the CIF's site labels (NiO AFM-II, tests/data/mcif/NiO_afm.cif): the
    preview is the CLI's input for the same pairs, and an unknown site is the CLI's refusal, word for word."""
    _ase()
    cif = REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm.cif"
    shutil.copyfile(cif, root / cif.name)
    args = {"code": "qe", "structure": cif.name, "calc_type": "SP", "method": "PBE"}
    sc = _ok(server.call("setup_code_preview", {**args, "values": {"method_dispersion": "none",
                                                                   "qe_starting_magnetization": {"Ni1": 0.6,
                                                                                                 "Ni2": -0.6}}}))
    p, written = _cli_written(tmp_path, "qe", cif, "--calc-type", "SP", "--method-functional", "PBE",
                              "--method-dispersion", "none", "--qe-starting-magnetization", "Ni1=0.6",
                              "--qe-starting-magnetization", "Ni2=-0.6")
    assert p.returncode == 0, p.stdout + p.stderr
    assert sc["text"] == written[sc["input"]]
    assert "Ni1 58.693400" in sc["text"] and "Ni2 58.693400" in sc["text"]
    text = _error(server.call("setup_code_preview", {**args, "values": {"qe_starting_magnetization": {"Ni3": 0.5}}}))
    assert text.strip() == ("'qe.starting_magnetization': the structure has no site Ni3 (its sites: Ni1, Ni2, O1)"), text


def test_setup_code_preview_of_a_finished_run_is_the_follow_up(server, root):
    """A finished pw.x run as the structure: the follow-up input, the parent's values with origin parent. A run MACE
    wrote has its run record beside it (``<stem>.mace.json`` with ``run.options`` and ``method_json``, the follow-up's
    contract): F04 gets the record of the golden ``diamond_relax`` input (the same diamond relax). The same run without
    one is refused with the CLI's reason."""
    _ase()
    stage("F04_diamond_relax", root)
    shutil.copyfile(GOLDEN_QE / "diamond_relax" / "job.mace.json",
                    root / "F04_diamond_relax" / "F04_diamond_relax.mace.json")
    run = "F04_diamond_relax/F04_diamond_relax.pwo"
    sc = _ok(server.call("setup_code_preview", {"code": "qe", "structure": run, "calc_type": "SP"}))
    assert sc["text"] and any(s["origin"] == "parent" for s in sc["settings"]), sc["settings"]
    stage("F04_diamond_relax", root / "bare")
    text = _error(server.call("setup_code_preview", {"code": "qe", "calc_type": "SP",
                                                     "structure": "bare/F04_diamond_relax/F04_diamond_relax.pwo"}))
    assert "F04_diamond_relax.pwo has no readable run record (F04_diamond_relax.mace.json)" in text, text


def test_setup_code_options_lists_axes_fields_and_the_values_schema(server, root):
    """The selection's menus and fields as GUI Setup draws them, and the ``values`` schema of ``to_mcp_schema``
    (each default the resolved one, ``validate_with_origins``)."""
    from mace.codes import labels, schema
    from mace.core.selection import PartialSelection
    sc = _ok(server.call("setup_code_options", {"code": "qe", "calc_type": "OPT"}))
    assert {"calc_type", "method", "dimensionality"} <= set(sc["axes"])
    assert {c["value"] for c in sc["axes"]["calc_type"]} >= {"SP", "OPT"}
    sel = PartialSelection(code="qe", calc_type="OPT", method=sc["default_method"])
    specs = schema.specs_for(sel)
    props = sc["values_schema"]["properties"]
    assert set(props) == {schema._mcp_name(s) for s in specs}
    resolved, _ = schema.validate_with_origins(specs, {}, sel)
    for s in specs:
        r = resolved.get(s.key)
        if r is not None and r.value is not None and s.type in ("int", "float", "bool", "choice", "str"):
            want = schema._surface(s, r.value, "mcp")
            du = labels.display_units("qe").get(s.key)          # a number in the unit its option lists (QE's Ry, bohr)
            assert props[schema._mcp_name(s)].get("default") == (du.to_display(want) if du else want), s.key
    fields = {f["key"]: f for f in sc["fields"]}
    assert fields["qe.ecutwfc"]["name"] == "qe_ecutwfc" and "origin" in fields["qe.ecutwfc"]
    text = _error(server.call("setup_code_options", {"code": "crystal"}))
    assert "CRYSTAL decks: use setup_d12_preview / setup_d3_preview" in text


# --- 2. setup_code_write -------------------------------------------------------------------------------------------

def test_setup_code_write_writes_the_cli_files_and_replacing_needs_confirm(server, root, tmp_path):
    _ase()
    cif = CIFS["diamond"]
    shutil.copyfile(cif, root / cif.name)
    args = {"code": "qe", "structure": cif.name, "calc_type": "OPT", "output_dir": "qe"}
    sc = _ok(server.call("setup_code_write", args))
    p, written = _cli_written(tmp_path, "qe", cif, "--calc-type", "OPT")
    assert p.returncode == 0, p.stdout + p.stderr
    assert sorted(Path(w).name for w in sc["written"]) == sorted(written)
    for name, text in written.items():
        if name.endswith(".pwi"):
            assert (root / "qe" / name).read_text(encoding="utf-8") == text
            assert sc["input"] == "qe/" + name
    pwi = next(root.joinpath("qe").glob("*.pwi"))
    edited = pwi.read_text(encoding="utf-8") + "! edited by hand\n"
    pwi.write_text(edited, encoding="utf-8")
    again = server.call("setup_code_write", args)
    assert again["isError"] and again["structuredContent"]["confirmation_required"] is True
    assert "qe/" + pwi.name in again["structuredContent"]["preview"]["existing"]
    assert pwi.read_text(encoding="utf-8") == edited                   # nothing replaced without confirm
    done = _ok(server.call("setup_code_write", dict(args, confirm=True)))
    assert pwi.read_text(encoding="utf-8") == written[pwi.name] and "qe/" + pwi.name in done["replaced"]
    hist = tmp_path / "history"
    assert any(f.is_file() and f.read_bytes() == edited.encode() for f in hist.rglob("*")), _listing(hist)


# --- 3. outputs_scan: every code ------------------------------------------------------------------------------------

def _mixed_folder(root):
    """A finished pw.x relax (F04_diamond_relax.pwo:521 "End of BFGS Geometry Optimization", :583 "JOB DONE."), a
    pw.x INPUT_ERROR (tests/data/qe/MANIFEST.json F13d_missing_upf classes ["INPUT_ERROR"]), a finished LAMMPS
    minimization (MANIFEST h3-diamond-opt) and a finished CRYSTAL SP (examples/gui/outputs/Si_sp.out)."""
    stage("F04_diamond_relax", root)
    stage("F13d_missing_upf", root)
    assemble("h3-diamond-opt", root / "lmp")
    (root / "crystal").mkdir()
    shutil.copyfile(EXAMPLES / "Si_sp.out", root / "crystal" / "Si_sp.out")


def test_outputs_scan_lists_every_code(server, root):
    from mace.codes import outputs
    _mixed_folder(root)
    sc = _ok(server.call("outputs_scan", {"recursive": True}))
    want = [{"path": r.path.relative_to(root).as_posix(), "code": r.code, "label": r.label, "outcome": r.outcome,
             "error_class": r.error_class, "calc_kind": r.calc_kind} for r in outputs.scan(root, recursive=True)]
    assert [r["code"] for r in want] == ["qe", "qe", "lammps"]
    assert sc["runs"][1:] == want                   # U-402: CRYSTAL's runs first, with the same fields
    assert {k: sc["runs"][0][k] for k in ("path", "code", "outcome", "error_class")} == {
        "path": "crystal/Si_sp.out", "code": "crystal", "outcome": "completed", "error_class": None}
    assert sc["by_code"] == {"crystal": 1, "qe": 2, "lammps": 1}
    assert sc["n_outputs"] == 4
    assert sc["counts"] == {"completesp": 1} and sc["outputs"] == {"completesp": ["crystal/Si_sp.out"]}
    by = {r["path"]: r for r in sc["runs"]}
    assert by["F04_diamond_relax/F04_diamond_relax.pwo"]["outcome"] == "completed"
    assert by["F13d_missing_upf/F13d_missing_upf.pwo"]["error_class"] == "INPUT_ERROR"
    assert by["lmp/job.log"]["error_class"] == "MIN_CONVERGED"


def test_outputs_scan_of_a_crystal_folder_is_unchanged(server, root):
    """The CRYSTAL-only answer of the base (50ac057f4, outputs_scan on a copy of examples/gui/outputs: the three
    buckets ``mace completion`` prints there, tests/test_out_scan.py BASE_DETAILED)."""
    for f in sorted(EXAMPLES.glob("*.out")):
        shutil.copyfile(f, root / f.name)
    sc = _ok(server.call("outputs_scan", {}))
    assert sc["n_outputs"] == 3
    assert sc["counts"] == {"completesp": 1, "ongoing": 1, "too_many_scf": 1}
    assert sc["outputs"] == {"ongoing": ["Ag2Br3_opt_unfinished.out"], "completesp": ["Si_sp.out"],
                             "too_many_scf": ["graphene_slab_sp.out"]}
    assert sc["by_code"] == {"crystal": 3}
    # U-402: the same runs in runs, with the fields every code's run carries
    assert {r["path"]: (r["code"], r["outcome"], r["error_class"]) for r in sc["runs"]} == {
        "Ag2Br3_opt_unfinished.out": ("crystal", "running", None), "Si_sp.out": ("crystal", "completed", None),
        "graphene_slab_sp.out": ("crystal", "failed", "too_many_scf")}


# --- 4. output_summary / output_properties of QE and LAMMPS ---------------------------------------------------------

# V2: F04_diamond_relax.pwo:523 "Final energy = -24.0758130570 Ry" x 13.605693122994 eV/Ry (CODATA 2018 Rydberg
# energy) = -327.56812414 eV
QE_FINAL_EV = -24.0758130570 * 13.605693122994
# V2: h3-diamond-opt job.log:86 "Energy initial, next-to-last, final =" last value 58.2194295757588 eV (units metal,
# job.log:4) for the 5x5x5 supercell (job.mace.json "multiplicity": 125): 58.2194295757588 / 125 eV per input cell
LAMMPS_FINAL_EV = 58.2194295757588 / 125


def test_output_summary_and_properties_of_qe_and_lammps(server, root):
    stage("F04_diamond_relax", root)
    assemble("h3-diamond-opt", root / "lmp")
    before = _listing(root)
    s = _ok(server.call("output_summary", {"path": "F04_diamond_relax/F04_diamond_relax.pwo"}))
    assert (s["code"], s["outcome"], s["calc_kind"], s["error_class"]) == ("qe", "completed", "OPT", "OPT_CONVERGED")
    assert s["status"] == "completed" and s["complete"] is True
    assert abs(s["energy_ev"] - QE_FINAL_EV) < 1e-6
    # the stored energy and ruling A1's corrected energy (no dispersion in this PBE run: equal)
    assert abs(s["properties"]["total_energy_ev"] - QE_FINAL_EV) < 1e-6
    assert abs(s["properties"]["total_energy_corrected_ev"] - QE_FINAL_EV) < 1e-6
    p = _ok(server.call("output_properties", {"path": "F04_diamond_relax/F04_diamond_relax.pwo",
                                              "names": ["total_energy_ev", "optimization_converged", "no_such"]}))
    assert p["properties"]["optimization_converged"] is True and p["missing"] == ["no_such"]
    assert abs(p["properties"]["total_energy_ev"] - QE_FINAL_EV) < 1e-6
    rows = codes.get("qe").extract(root / "F04_diamond_relax" / "F04_diamond_relax.pwo", "", "")
    full = _ok(server.call("output_properties", {"path": "F04_diamond_relax/F04_diamond_relax.pwo", "full": True}))
    assert set(full["properties"]) == set(rows)
    s = _ok(server.call("output_summary", {"path": "lmp/job.log"}))
    assert (s["code"], s["outcome"], s["calc_kind"], s["error_class"]) == ("lammps", "completed", "OPT",
                                                                           "MIN_CONVERGED")
    assert abs(s["energy_ev"] - LAMMPS_FINAL_EV) < 1e-9
    p = _ok(server.call("output_properties", {"path": "lmp/job.log", "names": ["ff_total_energy_ev"]}))
    assert abs(p["properties"]["ff_total_energy_ev"] - LAMMPS_FINAL_EV) < 1e-9
    assert _listing(root) == before                       # nothing written beside the runs


# --- 5. job_submit: every code's results are named and kept --------------------------------------------------------

def _queue_env(tmp_path):
    """The local queue opted in (tests/conftest.py keeps it off): its folder in ``tmp_path``, a workstation host
    name, no SLURM config, a PATH without any scheduler's tools, ``[scheduler] backend = "none"``."""
    sysbin = tmp_path / "sysbin"
    sysbin.mkdir()
    for src in ("/usr/bin", "/bin"):
        try:
            names = sorted(os.listdir(src))
        except OSError:
            continue
        for n in names:
            if n not in SCHEDULER_TOOLS and not os.path.lexists(sysbin / n):
                try:
                    os.symlink(os.path.join(src, n), sysbin / n)
                except OSError:
                    pass
    (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "none"\n', encoding="utf-8")
    env = _base_env(tmp_path)
    env.update(PATH=os.pathsep.join([os.path.dirname(sys.executable), str(sysbin)]),
               MACE_HOSTNAME="ws1.example.org", MACE_LOCAL_QUEUE_DIR=str(tmp_path / "q"),
               MACE_SLURM_CONF_PATHS=str(tmp_path / "no-slurm.conf"), TMPDIR=str(tmp_path / "tmp"),
               SCRATCH=str(tmp_path / "tmp"), MACE_FOLDER_SETTINGS="none")
    (tmp_path / "tmp").mkdir(exist_ok=True)
    return env


def _idle(qdir, timeout=120):
    """The local queue's runner has exited and no job is pending or running (bounded)."""
    end = time.monotonic() + timeout
    while True:
        p = Path(qdir) / "queue.json"
        q = json.loads(p.read_text()) if p.is_file() else {"jobs": [], "runner": None}
        if not q.get("runner") and not any(j["state"] in ("RUNNING", "PENDING") for j in q["jobs"]):
            return q
        if time.monotonic() > end:
            raise AssertionError("the local queue did not finish: %s" % json.dumps(q)[-2000:])
        time.sleep(0.2)


def test_job_submit_names_and_keeps_every_codes_results(root, tmp_path):
    env = _queue_env(tmp_path)
    c = Client(root, "--transport", "builtin", env=env)
    c.initialize()
    try:
        out = stage("F04_diamond_relax", root, xml=False)      # F04_diamond_relax.pwi + a finished .pwo
        write_upfs(out.parent / "pseudo", ("C",))              # the input's pseudo_dir './pseudo', C_std.upf
        first = out.read_bytes()
        r = c.call("job_submit", {"paths": ["F04_diamond_relax"]})
        assert r["isError"] and r["structuredContent"]["confirmation_required"] is True
        pv = r["structuredContent"]["preview"]
        assert pv["decks"] == ["F04_diamond_relax/F04_diamond_relax.pwi"]
        assert pv["existing_outputs_overwritten"] == ["F04_diamond_relax/F04_diamond_relax.pwo"]
        assert pv["scheduler"] == "none"
        action = r["structuredContent"]["action"]
        assert "submit 1 input" in action and "(overwriting 1 existing output)" in action, action
        assert "SLURM" not in action
        # scratch passes the CLI's --scratch (an absolute folder: local_run.scratch_choice)
        r = c.call("job_submit", {"paths": ["F04_diamond_relax"], "scratch": str(tmp_path / "scr")})
        assert r["structuredContent"]["preview"]["commands"] == [
            "mace submit F04_diamond_relax --scratch %s" % (tmp_path / "scr")]
        done = _ok(c.call("job_submit", {"paths": ["F04_diamond_relax"], "confirm": True}))
        assert done["submitted"] is True and done["results"][0]["job_ids"], done["results"]
        _idle(env["MACE_LOCAL_QUEUE_DIR"])
        hist = tmp_path / "history"
        assert any(f.is_file() and f.read_bytes() == first for f in hist.rglob("*")), _listing(hist)
        # a finished LAMMPS run: its log, final frame and trajectory (the files the job copies back)
        log = assemble("h5-diamond-md", root / "md")
        r = c.call("job_submit", {"paths": ["md"]})
        pv = r["structuredContent"]["preview"]
        assert pv["decks"] == ["md/job.lmp"]
        assert sorted(pv["existing_outputs_overwritten"]) == ["md/job.lammpstrj", "md/job.log",
                                                              "md/job_final.lammpstrj"], pv
        assert "(overwriting 3 existing outputs)" in r["structuredContent"]["action"]
        assert log.is_file()
    finally:
        _idle(env["MACE_LOCAL_QUEUE_DIR"])
        assert c.close() == 0


def test_job_submit_of_crystal_decks_is_unchanged(server, root):
    """tests/test_mcp_server.py's submit preview of a deck, with its finished .out named (the base's rule)."""
    deck = root / "mat.d12"
    deck.write_text("mat\nCRYSTAL\n0 0 0\n225\n5.64\n2\n11 0 0 0\n17 .5 .5 .5\nEND\n")
    shutil.copyfile(EXAMPLES / "Si_sp.out", root / "mat.out")
    r = server.call("job_submit", {"paths": ["mat.d12"], "track": True})
    pv = r["structuredContent"]["preview"]
    assert pv["decks"] == ["mat.d12"] and pv["commands"] == ["mace submit mat.d12 --track"]
    assert pv["existing_outputs_overwritten"] == ["mat.out"]
    assert "(overwriting 1 existing output)" in r["structuredContent"]["action"]


# --- 6. FC4 #2: a folder's inputs are those mace submit takes --------------------------------------------------------

def test_a_lammps_folder_submits_its_input_only(server, root):
    from mace.gui import submit as gsub
    folder = root / "lmp"
    assemble("h3-diamond-opt", folder)                    # job.lmp, job.data, job.log, job_final.lammpstrj
    shutil.copyfile(folder / "job.lmp", folder / "job.lmp.bak")
    sel = gsub.selection(root, [folder])
    assert [p.name for p in sel.decks] == ["job.lmp"] and sel.code == "lammps"
    r = server.call("job_submit", {"paths": ["lmp"]})
    assert r["structuredContent"]["preview"]["decks"] == ["lmp/job.lmp"]
    from mace.codes import inputs
    assert inputs.code_input_files(folder) == [folder / "job.lmp"]


# --- 7. FC4 #7: the vacuum threshold of mace calc and of the dimensionality hint ------------------------------------

def test_calc_run_passes_the_vacuum_threshold():
    from mace.mcp_server.tools import wrappers
    assert wrappers._calc_option("--vacuum-threshold=8") == "--vacuum-threshold=8"


def test_structure_inspect_takes_the_vacuum_threshold(server, root):
    _ase()
    shutil.copyfile(CIFS["hBN"], root / "hBN.cif")
    default = _ok(server.call("structure_inspect", {"path": "hBN.cif"}))["dimensionality_hint"]
    assert default["dim"] == "SLAB"
    # 100 Å of empty space is more than this cell holds (hBN.cif's c), so no axis counts as vacuum
    wide = _ok(server.call("structure_inspect", {"path": "hBN.cif", "vacuum_threshold": 100.0}))["dimensionality_hint"]
    assert wide["dim"] == "CRYSTAL", wide


# --- 8. properties_thermo: the GUI's Thermo view --------------------------------------------------------------------

def _stored_md(root):
    """h5-diamond-md stored by LAMMPS's store path into ``root/md/materials.db`` (tests/test_plotting_thermo.py)."""
    from mace.codes.lammps import extract, read
    from mace.database.materials import MaterialDatabase
    out = assemble("h5-diamond-md", root / "md")
    mid = json.loads(out.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
    db = MaterialDatabase(str(root / "md" / "materials.db"), str(root / "md" / "structures.db"))
    db.create_material(mid, "X", dimensionality="CRYSTAL")
    cid = db.create_calculation(mid, read.Run(out).kind, input_file=str(out.with_suffix(".lmp")),
                                work_dir=str(out.parent))
    extract.store(db, out, calc_id=cid)
    return out, root / "md" / "materials.db", cid


class _Root:
    """The served folder as the GUI routes read it (``mace.gui.server.GuiState``'s path rules)."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def note_names(self, *names):
        pass

    def resolve(self, rel, must_exist=True):
        from mace.gui.server import GuiState
        return GuiState.resolve(self, rel, must_exist)

    def rel(self, path):
        return Path(path).resolve().relative_to(self.root).as_posix()


def test_properties_thermo_is_the_gui_view(server, root, tmp_path):
    from mace.gui import properties_routes
    from mace.plotting import thermo
    out, db, cid = _stored_md(root)
    sc = _ok(server.call("properties_thermo", {"path": "md/job.log"}))
    gui = json.loads(json.dumps(properties_routes.thermo_view(_Root(root), out, None)))
    assert sc == gui and sc["state"] == "db" and sc["db"] == "md/materials.db"
    # mace plotting --thermo --format json draws the same numbers
    dest = tmp_path / "thermo.json"
    p = _mace(_cli_env(tmp_path), "plotting", "--thermo", out, "--db", db, "--format", "json", "-o", dest,
              cwd=tmp_path)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    cli = json.loads(dest.read_text(encoding="utf-8"))
    assert cli == thermo.view_model(db, cid) and cli["curves"] and cli["scalars"]
    # the same view model (its trajectory file is named relative to the served folder in the GUI's and the tool's)
    assert {k: v for k, v in sc.items() if k in cli and k != "trajectory"} == \
        {k: v for k, v in cli.items() if k != "trajectory"}
    # a run in no database: the GUI's own text for the same file (its NOT_IN_DB, the GUI's and the CLI's words since
    # REVIEW-P1-A finding 19)
    other = assemble("h3-diamond-opt", root / "opt")
    sc = _ok(server.call("properties_thermo", {"path": "opt/job.log"}))
    assert sc == json.loads(json.dumps(properties_routes.thermo_view(_Root(root), other, None)))
    assert sc["state"] == "not-in-db" and sc["message"] == thermo.NOT_IN_DB.format(name="job.log"), sc
    # the same run with a row and no thermo series stored: the view's note for that
    from mace.codes.lammps import read
    from mace.database.materials import MaterialDatabase
    mid = json.loads(other.with_suffix(".mace.json").read_text(encoding="utf-8"))["material_id"]
    db = MaterialDatabase(str(root / "opt" / "materials.db"), str(root / "opt" / "structures.db"))
    db.create_material(mid, "X", dimensionality="CRYSTAL")
    cid = db.create_calculation(mid, read.Run(other).kind, input_file=str(other.with_suffix(".lmp")),
                                work_dir=str(other.parent))
    db.update_calculation_status(cid, "completed", output_file=str(other))
    sc = _ok(server.call("properties_thermo", {"path": "opt/job.log"}))
    assert sc == json.loads(json.dumps(properties_routes.thermo_view(_Root(root), other, None)))
    assert sc["state"] == "db" and sc["message"] == thermo.NO_SERIES, sc


# --- 9. FC3 #7: an installed pseudopotential family is offered on every surface ------------------------------------

@pytest.fixture
def own_pseudo_root(tmp_path, monkeypatch):
    """A pseudopotential root of this test only (never the process's shared one, tests/conftest.py), holding the
    synthetic tarball family installed (tests/data/qe/pseudo_tarball)."""
    from mace.codes.qe import pseudo
    r = tmp_path / "pseudo-root"
    monkeypatch.setenv(pseudo.ROOT_ENV, str(r))
    pseudo.install_from_tarball(TEST_FAMILY, PSEUDO_TARBALL / ("%s.tar.gz" % TEST_FAMILY))
    yield r
    for folder, _, names in os.walk(r):
        os.chmod(folder, 0o755)
        for name in names:
            os.chmod(os.path.join(folder, name), 0o644)


def test_an_installed_pseudo_family_is_offered(own_pseudo_root, tmp_path, monkeypatch):
    _ase()
    from mace.codes import schema
    from mace.codes.qe import pseudo
    from mace.core.selection import PartialSelection
    sel = PartialSelection(code="qe", calc_type="SP", method="PBE", dimensionality=3)
    specs = schema.specs_for(sel)
    spec = next(s for s in specs if s.key == "qe.pseudo_family")
    assert spec.type == "dynamic_choice"
    enum = schema.to_mcp_schema(specs, sel)["properties"]["qe_pseudo_family"]["enum"]
    assert TEST_FAMILY in enum and "user" in enum and set(pseudo.BUNDLED) <= set(enum)
    assert schema.validate(specs, {"qe.pseudo_family": TEST_FAMILY}, sel)[1] == []
    # the default is unchanged: the value resolved without one is the one resolved with no family installed
    with_family = schema.validate(specs, {}, sel)[0].get("qe.pseudo_family")
    with monkeypatch.context() as m:
        m.setenv(pseudo.ROOT_ENV, str(tmp_path / "empty-root"))
        bare = schema.specs_for(sel)
        assert with_family == schema.validate(bare, {}, sel)[0].get("qe.pseudo_family")
    env = _cli_env(tmp_path, MACE_QE_PSEUDO_ROOT=str(own_pseudo_root))
    work = tmp_path / "cli"
    work.mkdir()
    shutil.copyfile(CIFS["diamond"], work / "diamond_opt.cif")
    p = _mace(env, "convert", "--code", "qe", "--batch", "diamond_opt.cif", "--calc-type", "SP",
              "--method-functional", "PBE", "--qe-pseudo-family", TEST_FAMILY, cwd=work)
    assert p.returncode == 0, p.stdout + p.stderr
    pwi = next(work.glob("*.pwi")).read_text(encoding="utf-8")
    assert "C_test.upf" in pwi                    # tests/data/qe/pseudo_tarball/...json elements.C.file
    p = _mace(env, "convert", "--code", "qe", "--batch", "diamond_opt.cif", "--calc-type", "SP",
              "--qe-pseudo-family", "no-such-family-1.0", cwd=work)
    assert p.returncode != 0
    assert pseudo.R_UNKNOWN.format(family="no-such-family-1.0") in p.stdout + p.stderr
    h = _mace(env, "convert", "--code", "qe", "--calc-type", "SP", "--help", cwd=work)
    assert TEST_FAMILY in h.stdout


def test_the_offered_families_without_an_installed_one_are_the_bundled_ones():
    """The shared root of this process holds no installed family: the offered set is the three bundled tables and
    the user folder, in the order of the setup list (qe/schema.py PSEUDO_FAMILIES)."""
    from mace.codes import schema
    from mace.codes.qe import schema as qe_schema
    from mace.core.selection import PartialSelection
    sel = PartialSelection(code="qe", calc_type="SP", method="PBE", dimensionality=3)
    specs = schema.specs_for(sel)
    assert schema.to_mcp_schema(specs, sel)["properties"]["qe_pseudo_family"]["enum"] == list(qe_schema.PSEUDO_FAMILIES)


# --- 10. tools/list over the real server ----------------------------------------------------------------------------

def test_tools_list_names_the_code_tools(server):
    tools = {t["name"]: t for t in server.request("tools/list")["result"]["tools"]}
    for name in ("setup_code_options", "setup_code_preview", "setup_code_write", "properties_thermo"):
        assert name in tools, name
    assert tools["setup_code_write"]["annotations"]["destructiveHint"] is True
    assert tools["setup_code_preview"]["annotations"]["readOnlyHint"] is True
    for name in ("job_submit", "outputs_scan", "output_summary", "output_properties"):
        text = tools[name]["description"]
        assert "Quantum ESPRESSO" in text and "LAMMPS" in text, (name, text)
    # job_submit names the scheduler this server submits to, as job_status does (SLURM by default here)
    assert ("SLURM" in tools["job_submit"]["description"]) == ("SLURM" in tools["job_status"]["description"])
    assert "vacuum_threshold" in tools["structure_inspect"]["inputSchema"]["properties"]


# --- 11. a number in the unit its option lists ----------------------------------------------------------------------

def _native(text, key):
    """A number of a pw.x namelist (``key = 1.0d-7``) or the damping time of a LAMMPS ``fix ... langevin`` line in
    fs (the LAMMPS manual, ``units``: time in fs for ``real``, in ps for ``metal``; ``fix langevin``: damp in time
    units)."""
    import re
    if key == "damp":
        unit = re.search(r"^units\s+(\S+)", text, re.M).group(1)
        damp = re.search(r"^fix\s+\S+\s+all\s+langevin\s+\S+\s+\S+\s+(\S+)\s+\d+", text, re.M).group(1)
        return float(damp) * {"real": 1.0, "metal": 1000.0}[unit]
    m = re.search(r"^\s*%s\s*=\s*([-+0-9.eEdD]+)" % re.escape(key), text, re.M)
    assert m, (key, text)
    return float(m.group(1).replace("d", "e").replace("D", "e"))


def _close(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


# (code, calculation, option key, the number typed, the unit setup_code_options lists, the input's key); INPUT_PW 7.5:
# conv_thr and etot_conv_thr in Ry, forc_conv_thr in Ry/Bohr, trust_radius_max in bohr
# (https://www.quantum-espresso.org/Doc/INPUT_PW.html#conv_thr, #etot_conv_thr, #forc_conv_thr, #trust_radius_max);
# LAMMPS's Langevin damping time in fs. md.seed is typed on both sides: an MD run draws its own otherwise. pw.x's
# own default where MACE writes none: trust_radius_max 0.8 bohr (INPUT_PW 7.5 #trust_radius_max, "Default: 0.8D0")
UNWRITTEN = {"trust_radius_max": 0.8}
TYPED = [("qe", "OPT", "scf.energy_tol", 1e-7, "Ry", "conv_thr"),
         ("qe", "OPT", "opt.energy_tol", 2e-5, "Ry", "etot_conv_thr"),
         ("qe", "OPT", "opt.grad_rms_tol", 5e-4, "Ry/bohr", "forc_conv_thr"),
         ("qe", "OPT", "opt.trust_radius_max", 0.6, "bohr", "trust_radius_max"),
         ("lammps", "MD", "md.friction", 250.0, "fs", "damp")]


@pytest.mark.parametrize("code, calc, key, typed, unit, native", TYPED)
def test_a_number_is_typed_in_the_unit_its_option_lists(server, root, tmp_path, code, calc, key, typed, unit, native):
    """Round 67 parity: setup_code_options lists each option's unit (the code's own, as mace convert's flag and GUI
    Setup take it) with its value and default in that unit (the untouched input's number); setup_code_preview with
    the number the CLI's flag takes writes the CLI's input, and the input holds the typed number (converted once)."""
    _ase()
    cif = CIFS["diamond"]
    shutil.copyfile(cif, root / cif.name)
    name = key.replace(".", "_")
    seed = {"md_seed": 777} if calc == "MD" else {}
    sc = _ok(server.call("setup_code_options", {"code": code, "structure": cif.name, "calc_type": calc}))
    row = next(f for f in sc["fields"] if f["key"] == key)
    assert row["units"] == unit, row
    (tmp_path / "d").mkdir()
    p, written = _cli_written(tmp_path / "d", code, cif, "--calc-type", calc)
    assert p.returncode == 0, p.stdout + p.stderr
    untouched = next(t for n, t in written.items() if n.endswith(INPUT_SUFFIX[code]))
    shown = UNWRITTEN[native] if native in UNWRITTEN and native not in untouched else _native(untouched, native)
    assert _close(row["default"], shown) and _close(row["value"], shown), (row, shown)
    assert _close(sc["values_schema"]["properties"][name]["default"], shown), sc["values_schema"]["properties"][name]
    pre = _ok(server.call("setup_code_preview", {"code": code, "structure": cif.name, "calc_type": calc,
                                                 "values": {name: typed, **seed}}))
    (tmp_path / "t").mkdir()
    p, written = _cli_written(tmp_path / "t", code, cif, "--calc-type", calc, row["flag"], repr(typed),
                              *(("--md-seed", "777") if seed else ()))
    assert p.returncode == 0, p.stdout + p.stderr
    assert pre["text"] == written[pre["input"]]
    assert _close(_native(pre["text"], native), typed), pre["text"]
    words = pre["command"].split()
    assert float(words[words.index(row["flag"]) + 1]) == typed, pre["command"]
    assert _close(next(s["value"] for s in pre["settings"] if s["key"] == key), typed), pre["settings"]
