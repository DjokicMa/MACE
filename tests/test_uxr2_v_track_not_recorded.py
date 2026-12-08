"""`mace run --track` when one input cannot be recorded (U-298, site 1): the input runs, and the run says so.

Reached through the real path: a `materials.db` that opens but cannot be written (read-only), so recording the
run's start fails; and a Quantum ESPRESSO input whose run record names no material. The input runs all the
same, with its own exit status; stderr says "mace run: <input> is not recorded in materials.db: <reason>." and
the closing summary repeats "Not recorded in materials.db: <input> (<reason>).", with "mace analyze
--extract-properties . records it afterwards." when a folder build would record the run (its output exists and
the build does not skip it); that command then records it. Through `mace_cli`, with a stub CRYSTAL that prints a
committed failed output (tests/data/charged_runs/box_not_neutral_serial.out) and the stub pw.x of
tests/test_local_run_qe.py."""
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_local_run_qe import F13A, GOLDEN, UPF, box  # noqa: F401 (box: fixture)

MACE_CLI = REPO_ROOT / "mace_cli"
FAILED_OUT = REPO_ROOT / "tests" / "data" / "charged_runs" / "box_not_neutral_serial.out"
DECK = ("diamond\nCRYSTAL\n0 0 0\n227\n3.567\n1\n6 0.125 0.125 0.125\nEND\n"
        "6 0\nEND\nDFT\nPBE\nEND\nSHRINK\n4 4\nEND\n")

# a CRYSTAL binary that prints a recorded output and fails; with STUB_WAIT_FOR it first waits for that file
STUB = r"""#!/bin/bash
echo "$(basename "$0") in $PWD" >> "$STUB_LOG"
cat > /dev/null
if [ -n "$STUB_WAIT_FOR" ]; then
  touch "$STUB_WAIT_FOR.started"
  for i in $(seq 600); do [ -e "$STUB_WAIT_FOR" ] && break; sleep 0.1; done
fi
cat "$STUB_OUT"
exit 1
"""
MPIRUN = "#!/bin/bash\necho \"mpirun $*\" >> \"$STUB_LOG\"\nshift 2\nexec \"$@\"\n"
LOGGER = "#!/bin/bash\necho \"$(basename \"$0\") $*\" >> \"$STUB_LOG\"\n"


def _module_in_login_shell() -> bool:
    r = subprocess.run(["bash", "--login", "-c", "type module"], stdin=subprocess.DEVNULL, capture_output=True,
                       text=True, env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"})
    return r.returncode == 0


pytestmark = pytest.mark.skipif(_module_in_login_shell(),
                                reason="a login shell here has `module`: the job script would load the real CRYSTAL")


def _exe(path: Path, text: str):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class RunBox:
    def __init__(self, root: Path):
        self.root = root
        stubs = root / "stubs"
        stubs.mkdir()
        _exe(stubs / "mpirun", MPIRUN)
        for name in ("python", "sbatch", "squeue", "module"):
            _exe(stubs / name, LOGGER)
        bindir = root / "ebroot" / "bin"
        bindir.mkdir(parents=True)
        for name in ("Pcrystal", "Pproperties", "crystal", "properties"):
            _exe(bindir / name, STUB)
        for d in ("home", "work", "xdg"):
            (root / d).mkdir()
        self.work = root / "work"
        self.log = root / "stub.log"
        self.env = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(root / "home"), "SCRATCH": str(root / "scratch"),
                    "EBROOTCRYSTAL": str(root / "ebroot"), "STUB_LOG": str(self.log), "STUB_OUT": str(FAILED_OUT),
                    "USER": "mace_no_such_user_zz", "XDG_RUNTIME_DIR": str(root / "xdg"), "MACE_NO_BANNER": "1",
                    "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8", "MACE_SITE_CONFIG": "none",
                    "PYTHONNOUSERSITE": "1"}

    def deck(self, name="dia.d12", text=DECK):
        (self.work / name).write_text(text)
        return self.work / name

    def popen(self, *args, **env):
        return subprocess.Popen([sys.executable, str(MACE_CLI), "run", *map(str, args)], cwd=str(self.work),
                                env={**self.env, **env}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def run(self, *args, **env):
        p = self.popen(*args, **env)
        out, err = p.communicate(timeout=300)
        return p.returncode, out, err

    def binary_runs(self):
        return [ln for ln in (self.log.read_text().splitlines() if self.log.exists() else [])
                if ln.split(" ", 1)[0] in ("Pcrystal", "crystal")]

    def build(self):
        r = subprocess.run([sys.executable, str(MACE_CLI), "analyze", "--extract-properties", "."], cwd=str(self.work),
                           env={**self.env, "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin"},
                           capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        return r


@pytest.fixture
def rbox(tmp_path):
    return RunBox(tmp_path)


def seed_db(path: Path):
    from mace.database.materials import MaterialDatabase
    MaterialDatabase(str(path), str(path.with_name("structures.db"))).create_material("other", "Si")


def calcs(db: Path):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        return conn.execute("SELECT material_id, status, output_file, started_at FROM calculations").fetchall()


ADVICE = " mace analyze --extract-properties . records it afterwards."


def test_a_read_only_database_runs_the_deck_and_says_so(rbox):
    rbox.deck()
    seed_db(rbox.work / "materials.db")
    os.chmod(rbox.work / "materials.db", 0o444)
    try:
        rc, out, err = rbox.run("--track", "-n", "1", "--timeout", "2m", "dia.d12")
    finally:
        for p in rbox.work.glob("materials.db*"):     # its -wal and -shm, made by the read-only open, too
            os.chmod(p, 0o644)
    assert rc == 1, out + err                                      # the stub's failure, not a refusal
    assert len(rbox.binary_runs()) == 1
    reason = "attempt to write a readonly database"
    assert f"mace run: dia.d12 is not recorded in materials.db: {reason}." in err.splitlines(), err
    assert f"Not recorded in materials.db: dia.d12 ({reason}).{ADVICE}" in out.splitlines(), out
    assert "warning: --track could not record" not in out + err
    assert calcs(rbox.work / "materials.db") == []
    rbox.build()                                                   # the advised command records the run
    assert [(m, s) for m, s, _, _ in calcs(rbox.work / "materials.db")] == [("dia", "failed")]


def test_a_run_record_without_a_material_runs_and_says_so(box):
    for name in ("job.pwi", "job.mace.json", "job.pseudo.sha256"):
        shutil.copyfile(GOLDEN / name, box.work / name)
    (box.work / "pseudo").mkdir()
    (box.work / "pseudo" / "C_std.upf").write_text(UPF)
    side = json.loads((box.work / "job.mace.json").read_text())
    side["material_id"] = ""
    (box.work / "job.mace.json").write_text(json.dumps(side))
    r = box.run("job.pwi", "--timeout", "10m", "-n", "2", "--track", STUB_PWO=str(F13A))
    assert r.returncode == 1, r.text
    assert any(ln.startswith("[1/1] job.pwi") for ln in r.stdout.splitlines()), r.stdout     # it ran
    assert (box.work / "job-local.o").is_file()
    assert "mace run: job.pwi is not recorded in materials.db: job.mace.json names no material id." in \
        r.stderr.splitlines(), r.stderr
    assert any(ln.startswith("Not recorded in materials.db: job.pwi (job.mace.json names no material id).")
               for ln in r.stdout.splitlines()), r.stdout
