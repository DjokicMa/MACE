"""The fake-code end-to-end tests' leftover-process check (test_fake_code_e2e._assert_clean) on two probes
run by a child pytest (REV-W14 nit 7).

The check skips the children the worker had before the module (an earlier file's kaleido server under
xdist, INT-W14 4611a162), but a direct child left by the module's own setup (leg A, a module fixture) is
still caught: the snapshot fixture is module-scoped and autouse, so it is set up before the module's other
fixtures.
"""
import os
import subprocess
import sys

from conftest import REPO_ROOT

HEAD = """
import subprocess
import pytest
from test_fake_code_e2e import _children_before, _assert_clean  # noqa: F401
"""

# a module fixture (as leg A) leaves a direct child running: caught
LEG_A = HEAD + """
@pytest.fixture(scope="module")
def leg_a():
    p = subprocess.Popen(["sleep", "57"])
    yield p
    p.kill()
    p.wait()


def test_first(leg_a, tmp_path):
    _assert_clean(tmp_path)
"""

# a child started before the module's tests (as an earlier file's kaleido server): skipped
EARLIER = HEAD + """
EARLY = subprocess.Popen(["sleep", "58"])


def test_first(tmp_path):
    try:
        _assert_clean(tmp_path)
    finally:
        EARLY.kill()
        EARLY.wait()
"""


def _probe(tmp_path, name, text):
    (tmp_path / f"test_{name}.py").write_text(text)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "tests")])
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist",
                           "--rootdir", str(tmp_path), "--basetemp", str(tmp_path / f"bt_{name}"),
                           str(tmp_path / f"test_{name}.py")],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
                          stdin=subprocess.DEVNULL)


def test_a_child_left_by_module_setup_is_caught(tmp_path):
    r = _probe(tmp_path, "leg_a", LEG_A)
    assert r.returncode == 1 and "sleep 57" in r.stdout, r.stdout[-3000:] + r.stderr[-2000:]


def test_a_child_from_before_the_module_is_skipped(tmp_path):
    r = _probe(tmp_path, "earlier", EARLIER)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
