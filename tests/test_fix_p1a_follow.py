"""A ``mace convert --code`` follow-up of a finished Quantum ESPRESSO or LAMMPS run starts from one parent-values
builder (``mace.codes.cli.follow_up_values``): the parent's own method (QE's functional and dispersion, LAMMPS's force
field) and the values the parent was given (origins user, parent, parent-mapped), never the values its writer or MACE
derived for the parent's method (MIXED §2.5a); a parent that did not complete is refused with the plan route's text;
the prompts and ``--explain-defaults`` show the values that are written.

Decision 43: "follow-ups match the parent by default and stay fully customizable"; Marcus, 2026-10-02: "the general
idea is if you are setting up followup calculations, the subsequent should preserve it unless the user manually wants
to make changes". The parents are real outputs (tests/data/qe, tests/data/lammps) with the record MACE writes for
them (``route_parity``'s single setup on the run's final structure, or PL-HP1's own records).
"""
import json
import re
import shutil

import pytest

from mace import codes
from mace.codes import cli, handoff

import route_parity as rp
from helpers import REPO_ROOT
from test_cli_code_qe import DIAMOND_CIF, child_env, mace

#: the parent's method and two given values (a cutoff and a k mesh typed on the parent's setup)
PBE_ARGV = ("--method-functional", "PBE", "--method-dispersion", "none", "--k-grid", "5", "5", "5",
            "--qe-ecutwfc", "60")


def _ase():
    return pytest.importorskip("ase", reason="the QE writer and the LAMMPS writer type structures with ASE")


def _site(tmp_path, monkeypatch):
    site = tmp_path / "site-parent.toml"
    site.write_text("", encoding="utf-8")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))


def qe_parent(tmp_path, monkeypatch, case, kind, argv=()):
    """The finished QE run ``case`` (its output and XML, never its input) with the record the single setup writes for
    it with ``argv`` (``write_input``'s own ``.mace.json``), in ``tmp_path/case``: the output path."""
    _ase()
    _site(tmp_path, monkeypatch)
    folder = tmp_path / case
    out = rp._qe_output(case, folder)
    structure = codes.get("qe").final_structure(out)
    run, typed, ns = rp.single_run("qe", kind, structure, case, out, argv, structure.periodicity)
    names = rp.written(run, typed, ns, folder / "parent-writer")
    (name,) = [n for n in names if n.endswith(".mace.json")]
    out.with_suffix(".mace.json").write_bytes(names[name])
    return out


def lammps_parent(tmp_path, rid, user_supercell=None):
    """PL-HP1's run ``rid`` with its own record (``user_supercell``: the record says the user set the supercell)."""
    from test_codes_lammps_read import assemble
    _ase()
    out = assemble(rid, tmp_path / rid)
    if user_supercell is not None:
        side = out.with_suffix(".mace.json")
        record = json.loads(side.read_text(encoding="utf-8"))
        record["run"]["options"]["lammps.supercell"] = {"note": "", "origin": "user", "value": user_supercell}
        side.write_text(json.dumps(record), encoding="utf-8")
    return out


def child(tmp_path, name="child"):
    work = tmp_path / name
    work.mkdir()
    return work


def sidecar(work):
    (side,) = list(work.glob("*.mace.json"))
    return json.loads(side.read_text(encoding="utf-8"))


def run_of(out):
    return json.loads(out.with_suffix(".mace.json").read_text(encoding="utf-8"))["run"]


def convert(tmp_path, work, *args, stdin=""):
    return mace(child_env(tmp_path), "convert", *args, cwd=work, stdin=stdin)


# --- 1, 2, 3: QE's method and the values its writer derived ---------------------------------------------------------

def test_a_qe_child_takes_the_parents_functional_and_dispersion(tmp_path, monkeypatch):
    out = qe_parent(tmp_path, monkeypatch, "F03_diamond_pbe_scf", "SP", PBE_ARGV)
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "qe", "--batch", "--calc-type", "SP", str(out))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    (pwi,) = list(work.glob("*.pwi"))
    text = pwi.read_text(encoding="utf-8")
    # PBE is the pseudopotential's own functional: no input_dft line (QE's default HSE06 writes input_dft = 'HSE')
    # and no dispersion (D3(BJ) writes vdw_corr = 'dft-d3')
    assert not re.search(r"(?m)^\s*input_dft\s*=\s*'HSE'", text) and "vdw_corr" not in text, text
    mine, theirs = sidecar(work)["run"], run_of(out)
    assert json.loads(mine["method_json"]) == json.loads(theirs["method_json"])
    assert json.loads(mine["method_json"])["name"] == "PBE"
    assert json.loads(mine["method_json"])["dispersion"] is None
    for key in ("qe.ecutwfc", "kmesh.grid"):                 # the two values typed on the parent's setup
        assert mine["options"][key]["origin"] == "parent", key
        assert mine["options"][key]["value"] == theirs["options"][key]["value"], key


def test_a_typed_functional_takes_its_own_screening(tmp_path, monkeypatch):
    out = qe_parent(tmp_path, monkeypatch, "F03_diamond_pbe_scf", "SP", PBE_ARGV)
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "qe", "--batch", "--calc-type", "SP", "--method-functional", "HSEsol",
                   str(out))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    run = sidecar(work)["run"]
    assert json.loads(run["method_json"])["name"] == "HSEsol"
    entry = run["options"]["qe.screening_parameter"]
    # 0.11 bohr⁻¹: libxc's own ω for HSEsol, which is CRYSTAL's HSEsol ω (CRYSTAL23 manual p. 137; the QE writer's
    # OMEGA_LIBXC), recomputed for the child's method, never carried as the parent's
    assert (entry["value"], entry["origin"]) == (0.11, "policy")


def test_a_hybrid_parents_atoms_only_rule_is_not_carried(tmp_path, monkeypatch):
    out = qe_parent(tmp_path, monkeypatch, "F04_diamond_relax", "OPT")
    theirs = run_of(out)
    assert json.loads(theirs["method_json"])["name"] == "HSE06"
    assert (theirs["options"]["opt.cell_relax"]["value"], theirs["options"]["opt.cell_relax"]["origin"]) == \
        (False, "policy")                                    # the hybrid rule: atoms only (PQ-H0 F7)
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "qe", "--batch", "--calc-type", "OPT", "--method-functional", "PBE",
                   "--method-dispersion", "none", str(out))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    (pwi,) = list(work.glob("*.pwi"))
    assert re.search(r"(?m)^\s*calculation = 'vc-relax'$", pwi.read_text(encoding="utf-8"))
    assert "_atomonly" not in pwi.name
    assert sidecar(work)["run"]["options"]["opt.cell_relax"]["origin"] != "parent"


# --- 4: a parent that did not complete ------------------------------------------------------------------------------

def test_a_failed_qe_parent_is_refused(tmp_path):
    _ase()
    src = REPO_ROOT / "tests" / "data" / "qe" / "F04n_relax_no_ions"
    folder = tmp_path / "parent"
    shutil.copytree(src, folder)
    out = folder / "F04n_relax_no_ions.pwo"
    assert not out.with_suffix(".mace.json").exists()        # refused as not completed before its record is read
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "qe", "--batch", "--calc-type", "SP", str(out))
    want = handoff.PARENT_NOT_COMPLETED.format(parent=codes.get("qe").label, job=out.stem, status="failed")
    assert proc.returncode == 2 and proc.stderr == want + "\n", proc.stderr[-3000:]
    assert "did not complete (its status is failed)" in proc.stderr
    assert not list(work.iterdir())


@pytest.mark.parametrize("rid", ["h4-diamond-rattled-maxiter3", "h4-EC-ftol0"])
def test_a_failed_lammps_parent_is_refused(tmp_path, rid):
    out = lammps_parent(tmp_path, rid)                    # MIN_MAXITER, both (MANIFEST.json observed_class)
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "lammps", "--batch", "--calc-type", "SP", str(out))
    want = handoff.PARENT_NOT_COMPLETED.format(parent=codes.get("lammps").label, job=out.stem, status="failed")
    assert proc.returncode == 2 and proc.stderr == want + "\n", proc.stderr[-3000:]
    assert not list(work.iterdir())


# --- 5: --explain-defaults shows what is written --------------------------------------------------------------------

def test_explain_defaults_shows_the_parents_values(tmp_path, monkeypatch):
    out = qe_parent(tmp_path, monkeypatch, "F03_diamond_pbe_scf", "SP", PBE_ARGV)
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "qe", "--batch", "--calc-type", "SP", "--explain-defaults", str(out))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    lines = proc.stdout.splitlines()

    def line(label):
        (got,) = [x for x in lines if x.strip().startswith(label + ":")]
        return got
    assert re.search(r"PBE \(from the parent\)$", line("Functional")), proc.stdout
    assert re.search(r"None \(from the parent\)$", line("Dispersion correction")), proc.stdout
    assert line("Wavefunction cutoff").endswith("60 Ry (from the parent)"), proc.stdout
    assert line("k-point mesh").endswith("5 × 5 × 5 (from the parent)"), proc.stdout
    assert not list(work.iterdir())                         # --explain-defaults writes nothing


# --- 6: LAMMPS's force field ----------------------------------------------------------------------------------------

def test_a_lammps_child_takes_the_parents_force_field(tmp_path):
    out = lammps_parent(tmp_path, "h7-diamond-opt-boxrelax-uff")
    assert json.loads(run_of(out)["method_json"])["name"] == "UFF"
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "lammps", "--batch", "--calc-type", "MD", str(out))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert json.loads(sidecar(work)["run"]["method_json"])["name"] == "UFF"
    names = [p.name for p in work.iterdir()]
    assert names and not [n for n in names if "UFF4MOF" in n], names
    typed = convert(tmp_path, child(tmp_path, "typed"), "--code", "lammps", "--batch", "--calc-type", "MD",
                    "--method-forcefield", "UFF4MOF", str(out))          # a typed force field still wins
    assert typed.returncode == 0, typed.stderr[-3000:]
    assert json.loads(sidecar(tmp_path / "typed")["run"]["method_json"])["name"] == "UFF4MOF"


# --- 7: the shown defaults are the written values (piped Enters) ----------------------------------------------------

def test_the_prompts_show_the_values_written(tmp_path, monkeypatch):
    out = qe_parent(tmp_path, monkeypatch, "F03_diamond_pbe_scf", "SP", PBE_ARGV)
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "qe", "--calc-type", "SP", str(out), stdin="\n" * 40)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert re.search(r"(?m)^\s*Functional: .*PBE · from the parent$", proc.stdout), proc.stdout
    assert re.search(r"(?m)^\s*Dispersion correction: .*None · from the parent$", proc.stdout), proc.stdout
    method = json.loads(sidecar(work)["run"]["method_json"])
    assert (method["name"], method["dispersion"]) == ("PBE", None)
    lmp = lammps_parent(tmp_path, "h7-diamond-opt-boxrelax-uff")
    lwork = child(tmp_path, "lammps-child")
    proc = convert(tmp_path, lwork, "--code", "lammps", str(lmp), stdin="\n" * 40)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert re.search(r"Select LAMMPS force field \(1-\d+\) \[UFF\]: ", proc.stdout), proc.stdout
    assert json.loads(sidecar(lwork)["run"]["method_json"])["name"] == "UFF"


# --- 8: the builder's contract (the GUI follow-up's seam) -----------------------------------------------------------

def test_the_builder_contract(tmp_path, monkeypatch):
    assert cli.FollowUp._fields == ("structure", "material", "parent_options", "values", "method", "ask", "refusal",
                                    "banner", "handoff", "asks")
    out = qe_parent(tmp_path, monkeypatch, "F03_diamond_pbe_scf", "SP", PBE_ARGV)
    sel = cli._selection("qe", "SP", None, "dft", 3)
    f = cli.follow_up_values(out, "qe", sel)
    assert f.refusal is None and f.ask is None and f.structure is not None and f.material
    assert f.parent_options == run_of(out)["options"]
    assert f.values["method.functional"] == "PBE" and f.values["method.dispersion"] == "none"
    assert f.values["qe.ecutwfc"] == 60.0 and list(f.values["kmesh.grid"]) == [5, 5, 5]
    given = {k for k, e in f.parent_options.items() if e.get("origin") in cli.PARENT_ORIGINS}
    assert set(f.values) - {"method.functional", "method.dispersion"} <= given     # no policy, manual or deviation
    assert "scf.tier" not in f.values and f.method.name == "PBE"
    bare = cli.follow_up_values(out, "qe", None)
    assert bare.values == {} and bare.ask is None and bare.refusal is None
    assert bare.method.name == "PBE" and bare.structure is not None
    cif = cli.follow_up_values(DIAMOND_CIF, "qe", sel)
    assert cif.refusal and cif.structure is None and cif.values == {}
    uff = cli.follow_up_values(lammps_parent(tmp_path, "h7-diamond-opt-boxrelax-uff"), "lammps", None)
    assert uff.refusal is None and uff.method.name == "UFF"
    md = lammps_parent(tmp_path / "set", "h5-hBN-md", user_supercell=[5, 5, 1])
    msel = cli._selection("lammps", "SP", None, "forcefield", 2)
    asked = cli.follow_up_values(md, "lammps", msel)
    assert asked.refusal is None and asked.ask is not None             # the MD frame is a supercell (LK37)
    kept = cli.follow_up_values(md, "lammps", msel, answer="parent")
    assert kept.ask is None and list(kept.values["lammps.supercell"]) == [5, 5, 1]



# --- the typed LK37 answer reaches the first banner (LMP-SET1's supercell item) -------------------------------------

def test_a_typed_supercell_answer_is_shown_from_the_first_banner(tmp_path):
    """An interactive follow-up given ``--lammps-supercell-from parent`` shows the parent's user-set supercell in the
    defaults banner, as it writes it (the rule's 1 1 1 for the 50-atom MD frame is what Enter at the ask would take)."""
    out = lammps_parent(tmp_path, "h5-hBN-md", user_supercell=[5, 5, 1])
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "lammps", "--calc-type", "SP", "--dimensionality", "2",
                   "--lammps-supercell-from", "parent", str(out), stdin="\n" * 20 + "n\n")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    banner = proc.stdout.split("keep these default settings?")[0]
    assert re.search(r"(?m)^\s*Supercell: 5 × 5 × 1 · from the parent$", banner), proc.stdout
    assert "The parent used a supercell you set" not in proc.stdout          # answered: not asked
    assert sidecar(work)["lammps"]["supercell"] == [5, 5, 1]


# --- a recovery resubmit keeps a sampled-frame branch (F1-17) --------------------------------------------------------

def test_a_recovery_resubmit_keeps_the_frame_branch(tmp_path):
    """The code recovery's resubmit carries the parent row's lineage keys, ``frame_branch`` among them, as the queue's
    own resubmit does, so a recovered row of a sampled-frame branch stays in its branch."""
    from types import SimpleNamespace
    from mace.recovery import code_recovery
    got = {}

    class Mgr:
        def register_run(self, path, *, work_dir, status, settings):
            got.update(settings)
            return "new-id"
    parent = {"workflow_id": "wf", "frame_branch": "frame-3", "unrelated": 1}
    calc = {"settings_json": json.dumps(parent), "calc_id": "c1", "error_type": "SCF", "work_dir": str(tmp_path)}
    assert code_recovery._register(Mgr(), calc, tmp_path / "x.in", SimpleNamespace(name="h"), {}) == "new-id"
    assert got["frame_branch"] == "frame-3" and got["workflow_id"] == "wf" and "unrelated" not in got


# --- a parent's dispersion is the default only while the child's functional takes it (REVIEW-FIX-P1-AD M1) ----------

def _method_of(work):
    m = json.loads(sidecar(work)["run"]["method_json"])
    return m["name"], m["dispersion"]


def test_a_nonlocal_functional_does_not_take_the_parents_d3(tmp_path, monkeypatch):
    """An HSE06-D3(BJ) parent and a vdW-DF2 child: vdW-DF2's kernel is its dispersion, so QE takes no other correction
    (the QE capability text NONLOCAL); the child gets its functional's own default, none, with one note naming the
    parent's form, as the single setup does for vdW-DF2 (M_P1 wrote vdW-DF2/none too)."""
    out = qe_parent(tmp_path, monkeypatch, "F04_diamond_relax", "OPT")
    assert json.loads(run_of(out)["method_json"])["dispersion"] == "D3BJ"
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "qe", "--batch", "--calc-type", "SP", "--method-functional", "vdW-DF2",
                   str(out))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert _method_of(work) == ("vdW-DF2", None)
    shown = convert(tmp_path, child(tmp_path, "explain"), "--code", "qe", "--batch", "--calc-type", "SP",
                    "--method-functional", "vdW-DF2", "--explain-defaults", str(out))
    assert shown.returncode == 0, shown.stderr[-3000:]
    (line,) = [x for x in shown.stdout.splitlines() if x.strip().startswith("Dispersion correction:")]
    assert "None (" in line and "(parent" not in line and "the parent's D3(BJ) does not apply" in line, line


def test_a_functional_without_d2_parameters_does_not_take_the_parents_d2(tmp_path, monkeypatch):
    """A PBE-D2 parent and a SCAN child: pw.x has no D2 s6 for SCAN (the QE capability's override limit, refused
    unless london_s6 is set), so the child takes SCAN's own default, D3(BJ), as M_P1 wrote it."""
    out = qe_parent(tmp_path, monkeypatch, "F03_diamond_pbe_scf", "SP",
                    ("--method-functional", "PBE", "--method-dispersion", "D2"))
    assert json.loads(run_of(out)["method_json"])["dispersion"] == "D2"
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "qe", "--batch", "--calc-type", "SP", "--method-functional", "SCAN",
                   str(out))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert _method_of(work) == ("SCAN", "D3BJ")
    same = child(tmp_path, "pbe")                             # the parent's own functional keeps its D2
    proc = convert(tmp_path, same, "--code", "qe", "--batch", "--calc-type", "SP", str(out))
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert _method_of(same) == ("PBE", "D2")


def test_the_walk_shows_the_childs_own_dispersion_default(tmp_path, monkeypatch):
    """Interactive, on the HSE06-D3(BJ) parent: "n" at the defaults, Enter at the structure and method-type
    questions, GGA (2) and vdW-DF2 (8); the dispersion question then shows [None], the default the child can write,
    and Enter through the rest writes vdW-DF2 with no dispersion (exit 0)."""
    out = qe_parent(tmp_path, monkeypatch, "F04_diamond_relax", "OPT")
    work = child(tmp_path)
    proc = convert(tmp_path, work, "--code", "qe", "--dimensionality", "3", "--calc-type", "SP", str(out),
                   stdin="n\n\n\n2\n8\n" + "\n" * 40)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "Select QE functional (1-11) [" in proc.stdout
    assert "Select QE dispersion correction (1-8) [None]: " in proc.stdout, proc.stdout
    assert _method_of(work) == ("vdW-DF2", None)


# --- the model axis: one filter for the CLI and the GUI follow-up; --explain-defaults lists it (M4, nit 3) ---------

def test_the_parent_model_filter_is_one_function(tmp_path):
    from mace.core.methods import MethodDescriptor
    backend = codes.get("lammps")
    read = cli.follow_up_values(lammps_parent(tmp_path, "h7-diamond-opt-boxrelax-uff"), "lammps", None)
    assert cli.parent_model_of(read, backend, "forcefield") == "UFF"
    other = read._replace(method=MethodDescriptor("forcefield", "NOT-A-LAMMPS-MODEL"))
    assert cli.parent_model_of(other, backend, "forcefield") is None      # the code's first model, as the CLI asks
    assert cli.parent_model_of(read._replace(method=None), backend, "forcefield") is None


def test_explain_defaults_lists_the_force_field_and_its_origin(tmp_path):
    out = lammps_parent(tmp_path, "h7-diamond-opt-boxrelax-uff")
    proc = convert(tmp_path, child(tmp_path), "--code", "lammps", "--batch", "--calc-type", "MD", "--explain-defaults",
                   str(out))
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = proc.stdout.splitlines()
    assert lines[lines.index("LAMMPS defaults (value, origin):") + 1] == "  Force field: UFF (from the parent)"
    typed = convert(tmp_path, child(tmp_path, "typed"), "--code", "lammps", "--batch", "--calc-type", "MD",
                    "--method-forcefield", "UFF4MOF", "--explain-defaults", str(out))
    assert "  Force field: UFF4MOF (yours)" in typed.stdout.splitlines(), typed.stdout


def test_a_run_reads_its_parent_once_more_than_the_source_check(tmp_path, monkeypatch):
    """mace convert --code reads a finished run in _source and once more in the run (kept for every question,
    --explain-defaults and the write), not at each of them (REVIEW-FIX-P1-AD nit 6)."""
    out = qe_parent(tmp_path, monkeypatch, "F03_diamond_pbe_scf", "SP", PBE_ARGV)
    calls = []
    real = cli.follow_up_values

    def counted(path, code, selection, **kw):
        calls.append(selection)
        return real(path, code, selection, **kw)
    monkeypatch.setattr(cli, "follow_up_values", counted)
    monkeypatch.chdir(child(tmp_path))
    assert cli.convert_main(["--code", "qe", "--batch", "--calc-type", "SP", "--explain-defaults", str(out)]) == 0
    assert calls == [None, None]
