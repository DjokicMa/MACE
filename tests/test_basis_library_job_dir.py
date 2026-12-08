"""basis_library reads the bundled families from a job directory too.

copy_dependencies copies basis_library.py into a job directory without the
basis_sets/ beside it. read_record already finds the library through the
basis path (the checkout's or $MACE_HOME's), but load_family - and with it
shell_count, soc_basis_record and iter_records - read only the module's own
basis_sets/ and failed there. They now fall back to $MACE_HOME's.

Since the move into mace/codes/crystal/d12/ (decision 46) the copies are the
old path's stand-ins, so the job directory is imported as a job imports it:
`import _mace_path`, then `import basis_library`, in a child whose sys.path is
the job directory only (`python -I`), so neither this checkout's sys.path nor
an already imported module stands in for the copies.
"""
import os
import shutil
import subprocess
import sys

from conftest import REPO_ROOT

NOT_FOUND = "MACE package not found: run this script through 'mace', or set MACE_HOME to the MACE install"

CHILD = (
    "import os, sys\n"
    "sys.path.insert(0, os.getcwd())\n"
    "import _mace_path\n"
    "import basis_library as lib\n"
    "home = os.path.realpath(os.environ['MACE_HOME'])\n"
    "assert os.path.realpath(lib.__file__).startswith("
    "os.path.join(home, 'mace', 'codes', 'crystal', 'd12') + os.sep), lib.__file__\n"
    "assert not os.path.exists('basis_sets')\n"
    "assert lib.shell_count('full.basis.triplezeta', '8') > 0\n"
    "assert '282' in lib.load_family('full.basis.triplezeta').keys()\n"
    "print('ok')\n")


def _job_dir(tmp_path):
    for name in ("basis_library.py", "basis_file_check.py", "_mace_path.py"):
        shutil.copy(REPO_ROOT / "Crystal_d12" / name, tmp_path / name)
    return tmp_path


def _child(job, code, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    env.update(extra)
    return subprocess.run([sys.executable, "-I", "-c", code], cwd=str(job), env=env, capture_output=True,
                          text=True, timeout=120)


def test_load_family_uses_mace_home_from_a_job_dir(tmp_path):
    r = _child(_job_dir(tmp_path), CHILD, MACE_HOME=str(REPO_ROOT))
    assert (r.returncode, r.stdout) == (0, "ok\n"), r.stderr


def test_without_mace_home_it_still_says_what_is_missing(tmp_path):
    # the job directory's stand-ins need the MACE package; without MACE_HOME the bootstrap names what is missing
    code = "import os, sys\nsys.path.insert(0, os.getcwd())\nimport _mace_path\nimport basis_library\n"
    r = _child(_job_dir(tmp_path), code)
    assert (r.returncode, r.stdout, r.stderr) == (2, "", NOT_FOUND + "\n")
