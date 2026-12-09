"""`mace run` of a Quantum ESPRESSO input (contracts/QE.md Q14 block 7, QC13; PQ-E): through `mace_cli`
subprocesses with stub `module`, `mpirun` and `pw.x` executables on PATH (the pattern of
tests/test_mace_run_cli.py), the stub pw.x printing a PQ-H0 fixture output.

The `mace_cli` children see the `qe` code through a `sitecustomize.py` the test writes into a tmp folder and
puts on the child's PYTHONPATH only (FIX-BRF-W16b, CRT-W16b N3): a `sys.meta_path` finder that registers `qe`
once `mace.codes` has executed, when it is not registered already (from PQ-H1a on it adds nothing). It
imports no `mace` module at interpreter start. A case that names ``STUB_CORES`` in the child's environment gets
that many CPUs from ``os.sched_getaffinity`` there, so `mace run`'s check of the ranks against the cores this
process may use (``local_run.available_cores``) does not depend on the machine (GitHub's runner has 4 cores).
"""
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

from mace import codes
from mace.submission import local_run

MACE_CLI = REPO_ROOT / "mace_cli"
QE_DATA = REPO_ROOT / "tests" / "data" / "qe"
F03 = QE_DATA / "F03_diamond_pbe_scf"            # pw.x 7.4.1 SCF of diamond, JOB DONE. (PQ-H0)
F13A = QE_DATA / "F13a_scf_maxstep" / "F13a_scf_maxstep.pwo"   # SCF not converged (PQ-H0 F13a)
GOLDEN = QE_DATA / "golden_inputs" / "diamond_sp"   # a MACE-written input and sidecar (PQ-B)

UPF = '<UPF version="2.0.1">\n<PP_HEADER element="C" pseudo_type="NC" z_valence="4.0"/>\n</UPF>\n'

SITECUSTOMIZE = r'''
import importlib.abc
import importlib.machinery
import os
import sys

if os.environ.get("STUB_CORES"):
    _CPUS = set(range(int(os.environ["STUB_CORES"])))
    os.sched_getaffinity = lambda pid: set(_CPUS)


class _RegisterQE(importlib.abc.MetaPathFinder):
    """Register qe once mace.codes has executed (test only; no mace import here)."""

    def find_spec(self, name, path=None, target=None):
        if name != "mace.codes":
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None:
            return None
        inner = spec.loader

        class _Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return inner.create_module(spec)

            def exec_module(self, module):
                inner.exec_module(module)
                try:
                    module.entry("qe")
                except module.UnknownCode:
                    module.register(module.CodeEntry("qe", "mace.codes.qe.backend:QEBackend", "QE"))

        spec.loader = _Loader()
        return spec


sys.meta_path.insert(0, _RegisterQE())
'''

MPIRUN = """#!/bin/bash
echo "mpirun $*" >> "$STUB_LOG"
shift 2
exec "$@"
"""
PW = """#!/bin/bash
echo "pw.x $* in $PWD" >> "$STUB_LOG"
[ -f pseudo/C_std.upf ] || { echo "stub pw.x: no staged pseudopotential"; exit 1; }
cat "$STUB_PWO"
mkdir -p out/pwscf.save && echo "<qes/>" > out/pwscf.save/data-file-schema.xml
"""
LOGGER = """#!/bin/bash
echo "$(basename "$0") $*" >> "$STUB_LOG"
"""


def _module_in_login_shell() -> bool:
    r = subprocess.run(["bash", "--login", "-c", "type module"], stdin=subprocess.DEVNULL, capture_output=True,
                       text=True, env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"})
    return r.returncode == 0


pytestmark = pytest.mark.skipif(
    _module_in_login_shell(), reason="a login shell here has `module`: the job script would load the real QE")


def _exe(path: Path, text: str):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def box(tmp_path):
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    _exe(stubs / "mpirun", MPIRUN)
    _exe(stubs / "pw.x", PW)
    for name in ("module", "python", "sbatch", "squeue"):
        _exe(stubs / name, LOGGER)
    custom = tmp_path / "sitecustom"
    custom.mkdir()
    (custom / "sitecustomize.py").write_text(SITECUSTOMIZE)
    for d in ("home", "work", "xdg"):
        (tmp_path / d).mkdir()

    class Box:
        root = tmp_path
        work = tmp_path / "work"
        scratch = tmp_path / "scratch"
        log = tmp_path / "stub.log"
        env = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(tmp_path / "home"), "SCRATCH": str(tmp_path / "scratch"),
               "STUB_LOG": str(tmp_path / "stub.log"), "STUB_PWO": str(F03 / "F03_diamond_pbe_scf.pwo"),
               "USER": "mace_no_such_user_zz", "XDG_RUNTIME_DIR": str(tmp_path / "xdg"), "MACE_NO_BANNER": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8", "MACE_SITE_CONFIG": "none",
               "MACE_HOME": str(REPO_ROOT), "PYTHONPATH": str(custom), "PYTHONNOUSERSITE": "1"}

        def handwritten(self, name="job", where=None, pseudo=True):
            where = where or self.work
            where.mkdir(parents=True, exist_ok=True)
            p = where / f"{name}.pwi"
            shutil.copyfile(F03 / "F03_diamond_pbe_scf.pwi", p)
            if pseudo:
                (where / "pseudo").mkdir(exist_ok=True)
                (where / "pseudo" / "C_std.upf").write_text(UPF)
            return p

        def run(self, *args, timeout=120, **env):
            e = {**self.env, **env}
            r = subprocess.run([sys.executable, str(MACE_CLI), "run", *map(str, args)], cwd=str(self.work), env=e,
                               capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
            r.text = r.stdout + r.stderr
            return r

        def stub_log(self):
            return self.log.read_text() if self.log.exists() else ""

    return Box()


@pytest.mark.parametrize("timeout,expected", [
    # stop_after = max(T - max(T/10, 600), 60) s (contracts/QE.md:426, Q14 block 7; brief PQ-E §1.5):
    (3600, 3000),     # 1h: 3600 - max(360, 600) = 3000
    (7200, 6480),     # 2h: 7200 - max(720, 600) = 6480
    (600, 60),        # 10m: 600 - max(60, 600) = 0, floored to 60
    (90, 60),         # 90s: 90 - max(9, 600) = -510, floored to 60
])
def test_stop_after(timeout, expected):
    from mace.codes.qe import runtime
    assert runtime.stop_after(timeout) == expected


def test_a_handwritten_input_runs_and_gets_its_sidecars(box):
    inp = box.handwritten()
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2")
    assert r.returncode == 0, r.text
    assert "completed" in r.text
    script = (box.work / ".mace_local" / "job.sh").read_text().split("\n")
    assert "export scratch=$SCRATCH/qe" in script            # submitqe.sh, not the CRYSTAL template
    assert "MACE_STOP_AFTER=60" in script                    # 10m: the 60 s floor (test_stop_after)
    assert "MACE_NK=1" in script                             # no n_irr in a hand-written sidecar: one pool
    assert f"MACE_PSEUDO_SRC={box.work / 'pseudo'}" in script
    assert "mpirun -n 2 pw.x -nk 1 -i job.pwi" in box.stub_log()
    out = (box.work / "job.pwo").read_text()
    assert "JOB DONE." in out and "MACE: " in out
    assert (box.work / "job.xml").read_text().strip() == "<qes/>"
    assert not (box.scratch / "qe" / "job").exists()         # the run directory is removed after every run
    side = json.loads((box.work / "job.mace.json").read_text())
    from mace.core.identity import material_id_from_file
    assert side["material_id"] == material_id_from_file(str(inp))
    assert side["material_id_note"] == "material id from the input file name (hand-written input)"
    assert side["run"]["qe"]["foreign_input"] is True and side["periodicity"] == 3
    sha = hashlib.sha256(UPF.encode()).hexdigest()
    assert (box.work / "job.pseudo.sha256").read_text() == f"{sha}  C_std.upf\n"
    assert inp.read_bytes() == (F03 / "F03_diamond_pbe_scf.pwi").read_bytes()    # never rewritten


def test_a_mace_written_input_uses_its_sidecar(box):
    """diamond_sp's sidecar: n_irr 72, nspin 2, PBE; on 8 ranks nk = 2 (largest divisor of 8 with 8/nk >= 4);
    --timeout 1h -> MACE_STOP_AFTER = 3600 - 600 = 3000. The child sees 8 CPUs (STUB_CORES): mace run rightly
    refuses more ranks than the cores this process may use, and GitHub's runner has 4."""
    for name in ("job.pwi", "job.mace.json"):
        shutil.copyfile(GOLDEN / name, box.work / name)
    (box.work / "pseudo").mkdir()
    (box.work / "pseudo" / "C_std.upf").write_text(UPF)
    sha = hashlib.sha256(UPF.encode()).hexdigest()
    (box.work / "job.pseudo.sha256").write_text(f"{sha}  C_std.upf\n")
    r = box.run("job.pwi", "--timeout", "1h", "-n", "8", STUB_CORES="8")     # 8 ranks on any machine
    assert r.returncode == 0, r.text
    script = (box.work / ".mace_local" / "job.sh").read_text().split("\n")
    assert "MACE_NK=2" in script and "MACE_STOP_AFTER=3000" in script
    assert "-nk 2 -i job.pwi" in box.stub_log()
    assert json.loads((box.work / "job.mace.json").read_text()) == json.loads((GOLDEN / "job.mace.json").read_text())


def test_a_failed_run_reports_its_class(box):
    box.handwritten()
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2", STUB_PWO=str(F13A))
    assert r.returncode == local_run.EXIT_FAILED, r.text
    assert "FAILED" in r.text and "SCF_NOT_CONVERGED" in r.text


def test_a_checksum_mismatch_stops_before_pw_x(box):
    box.handwritten()
    (box.work / "job.pseudo.sha256").write_text("0" * 64 + "  C_std.upf\n")
    (box.work / "job.mace.json").write_text(json.dumps({"run": {"qe": {"foreign_input": True}}}))
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2")
    assert r.returncode == local_run.EXIT_FAILED, r.text
    assert "pw.x " not in box.stub_log()
    assert "pseudopotential checksum mismatch" in (box.work / "job.pwo").read_text()


def test_a_missing_pseudopotential_is_refused_before_anything_is_generated(box):
    box.handwritten(pseudo=False)
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2")
    assert r.returncode == local_run.EXIT_REFUSED, r.text
    lines = r.stderr.splitlines()
    i = next(i for i, l in enumerate(lines) if "C_std.upf named in ATOMIC_SPECIES is not in" in l)
    assert lines[i + 1].strip() == str(box.work / "pseudo")
    assert not (box.work / ".mace_local").exists()
    assert not (box.work / "job.mace.json").exists() and not (box.work / "job.pseudo.sha256").exists()


def test_a_file_no_code_claims_keeps_the_refusal(box):
    (box.work / "x.txt").write_text("hello\n")
    r = box.run("x.txt")
    assert r.returncode == local_run.EXIT_REFUSED
    assert "mace run: x.txt is not a .d12 or .d3 deck" in r.text


def test_a_directory_runs_only_its_decks(box):
    box.handwritten(where=box.work / "sub")
    r = box.run("sub")
    assert r.returncode == local_run.EXIT_REFUSED
    assert "no .d12 or .d3 decks in" in r.text and "no decks to run" in r.text
    assert not (box.work / "sub" / ".mace_local").exists()


def test_scratch_puts_the_chosen_directory_first(box):
    box.handwritten()
    chosen = box.root / "chosen"
    chosen.mkdir()
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2", "--scratch", str(chosen))
    assert r.returncode == 0, r.text
    script = (box.work / ".mace_local" / "job.sh").read_text().split("\n")
    assert local_run.scratch_line(str(chosen)) in script
    assert '  if grep -q "JOB DONE." "$DIR/$JOB.pwo" 2>/dev/null; then' in script
    assert f"in {chosen}/qe/job/run-local-" in box.stub_log()
    assert "removed" in (box.work / "job.pwo").read_text()


def test_the_in_process_deck_and_script_equal_the_child_s(box, monkeypatch):
    """The control of CRT-W16b N3: with qe registered in-process, collect_decks/Deck/generate_script give
    the Deck and the job script the mace_cli child writes."""
    inp = box.handwritten()
    try:
        codes.entry("qe")
        added = False
    except codes.UnknownCode:
        codes.register(codes.CodeEntry("qe", "mace.codes.qe.backend:QEBackend", "QE"))
        added = True
    try:
        for k, v in box.env.items():
            if k not in ("PATH", "PYTHONPATH"):
                monkeypatch.setenv(k, v)
        monkeypatch.setenv("PATH", box.env["PATH"])
        (deck,) = local_run.collect_decks([str(inp)])
        assert (deck.code, deck.kind, deck.calc_type, deck.scratch_subdir) == ("qe", "scf", "SP", "qe")
        assert deck.out == inp.with_suffix(".pwo") and deck.generator.name == "submitqe.sh"
        local_run.prepare_inputs([deck])
        mine = local_run.generate_script(deck, None, 600, 2).read_text()
    finally:
        if added:
            codes._unregister("qe")
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2")
    assert r.returncode == 0, r.text
    assert (box.work / ".mace_local" / "job.sh").read_text() == mine


def test_track_records_the_sidecar_material_id(box):
    """mace run --track of a MACE-written .pwi: the materials row and the calculation carry the sidecar's
    material id (CORE R2; BRF-W17a hazard: the .d12 reader named it after the file), formula C2 (two C in
    diamond_sp's ATOMIC_POSITIONS)."""
    import sqlite3
    for name in ("job.pwi", "job.mace.json"):
        shutil.copyfile(GOLDEN / name, box.work / name)
    (box.work / "pseudo").mkdir()
    (box.work / "pseudo" / "C_std.upf").write_text(UPF)
    sha = hashlib.sha256(UPF.encode()).hexdigest()
    (box.work / "job.pseudo.sha256").write_text(f"{sha}  C_std.upf\n")
    r = box.run("--track", "job.pwi", "--timeout", "10m", "-n", "2")
    assert r.returncode == 0, r.text
    want = json.loads((GOLDEN / "job.mace.json").read_text())["material_id"]
    db = sqlite3.connect(str(box.work / "materials.db"))
    try:
        assert db.execute("select material_id, formula, source_type from materials").fetchall() == \
            [(want, "C", "pwi")]   # reduced; the cell C2 is in metadata_json (U-297)
        assert db.execute("select material_id, calc_type from calculations").fetchall() == [(want, "SP")]
    finally:
        db.close()
