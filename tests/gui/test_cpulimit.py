"""Per-process CPU-time limits (plan D18/D19): the limit and per-pid use, the
banner, clirun's classification of a kernel kill, the pool (a worker killed
by its limit fails only its own task; idle recycling), the ML worker restart
rule and the server's own clean stop. (A database build the limit stops is
continued by the next build: tests/test_db_build_resume.py.)"""
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import guiharness as H
from mace.gui import clirun, cpulimit

linux = pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")


def test_limit_from_getrlimit(monkeypatch):
    import resource
    monkeypatch.delenv("MACE_GUI_TEST_CPU_LIMIT_S", raising=False)
    monkeypatch.setattr(resource, "getrlimit", lambda k: (7200, 7200))
    assert cpulimit.limit() == 7200.0
    monkeypatch.setattr(resource, "getrlimit", lambda k: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    assert cpulimit.limit() is None
    monkeypatch.setenv("MACE_GUI_TEST_HOOKS", "1")
    monkeypatch.setenv("MACE_GUI_TEST_CPU_LIMIT_S", "120")
    assert cpulimit.limit() == 120.0


@linux
def test_checks_land_between_the_stop_share_and_the_kill():
    """Once a minute under a long limit; under a short one at least three checks fit in the last 3 %."""
    assert cpulimit.check_every(7200) == 60.0
    assert cpulimit.check_every(600) == pytest.approx(6.0)
    assert cpulimit.check_every(60) == 2.0
    for lim in (600, 1800, 7200):
        assert 3 * cpulimit.check_every(lim) <= (1 - cpulimit.STOP_AT) * lim + 1e-9


def test_used_reads_proc():
    before = cpulimit.used(os.getpid())
    end = time.process_time() + 0.3
    while time.process_time() < end:
        pass
    after = cpulimit.used(os.getpid())
    assert after - before >= 0.2
    assert cpulimit.used(999999999) is None


def _banner(tmp_path, wrap=None, **env):
    e = H.env(tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", **env)
    cmd = [sys.executable, str(H.MACE_CLI), "--no-banner", "gui", "--dir", str(tmp_path), "--port", "0"]
    if wrap:
        cmd = ["bash", "-c", wrap + ' "$@"', "x"] + cmd
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=e, start_new_session=True)
    out = []
    try:
        for _ in range(30):
            line = p.stdout.readline()
            out.append(line)
            if not line or line.startswith("Press Ctrl+C"):
                break
    finally:
        p.terminate()
        p.wait(15)
    return "".join(out)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_banner_only_with_a_finite_limit_and_not_in_a_job(tmp_path):
    out = _banner(tmp_path, "ulimit -S -t 3600; exec")
    assert "This node limits each process to 60 CPU minutes." in out
    out = _banner(tmp_path, "ulimit -S -t 3600; exec", SLURM_JOB_ID="123")
    assert "CPU minutes" not in out
    out = _banner(tmp_path)
    if cpulimit.limit() is None:
        assert "CPU minutes" not in out


@linux
@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_clirun_classifies_a_kernel_kill(tmp_path):
    burn = [ "bash", "-c", f'ulimit -t 2; exec {sys.executable} -c "while 1: pass"']
    r = clirun.run(burn, tmp_path, timeout=60)
    assert r.returncode in (-9, -24) and r.cpu_limit is True
    # a plain SIGKILL at low CPU is not the limit
    p_argv = [sys.executable, "-c", "import os, signal, time; time.sleep(0.6); os.kill(os.getpid(), signal.SIGKILL)"]
    r = clirun.run(p_argv, tmp_path, timeout=60)
    assert r.returncode == -9 and r.cpu_limit is False


#: an HPCC dev node's CPU-time limit (ulimit -t, soft = hard = 2 h): a server a test starts under it has workers whose
#: own limit is already finite when the pool first reads it (common §5.3 b: the node fact set by the test itself)
NODE_LIMIT_S = 7200


def _under_limit(seconds):
    """preexec_fn: H.die_with_pytest, then a soft CPU-time limit of `seconds` (at most the hard limit)."""
    def run():
        H.die_with_pytest()
        if seconds:
            import resource
            hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
            soft = seconds if hard == resource.RLIM_INFINITY else min(seconds, hard)
            resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    return run


#: the math libraries' thread variables; CI's runner sets none of them, so numpy's OpenBLAS starts a thread per core
MATH_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class Srv:
    def __init__(self, tmp, cpu_limit=None, unset=(), **env):
        root = tmp / "served"
        root.mkdir(exist_ok=True)
        (tmp / "tmp").mkdir(exist_ok=True)
        e = H.env(tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1", TMPDIR=str(tmp / "tmp"),
                  XDG_RUNTIME_DIR=str(tmp / "run"), **env)
        for k in unset:
            e.pop(k, None)
        (tmp / "run").mkdir(exist_ok=True)
        self.p = H.ServerProcess([sys.executable, str(H.MACE_CLI), "--no-banner", "gui", "--dir", str(root),
                                  "--port", "0", "--token", H.TOKEN], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e,
                                 start_new_session=True, preexec_fn=_under_limit(cpu_limit))
        self.lines = []
        for _ in range(40):
            line = self.p.stdout.readline()
            self.lines.append(line)
            m = re.search(r"http://127\.0\.0\.1:(\d+)(/s/[^/]+/)", line)
            if m:
                self.port, self.prefix = int(m.group(1)), m.group(2)
                break
        threading.Thread(target=lambda: [self.lines.append(x) for x in self.p.stdout], daemon=True).start()
        self.tmp = tmp

    def req(self, route, body=None, timeout=120):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        h = {"X-Mace-Token": H.TOKEN, "X-Requested-With": "mace-gui", "Content-Type": "application/json"}
        c.request("POST" if body is not None else "GET", self.prefix + "api/" + route,
                  body=json.dumps(body) if body is not None else None, headers=h)
        r = c.getresponse()
        data = json.loads(r.read() or b"{}")
        c.close()
        return r.status, data

    def wait_task(self, tid, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            st, d = self.req("tasks")
            t = next((x for x in d["tasks"] if x["id"] == tid), None)
            if t and t["state"] in ("done", "failed", "canceled"):
                return t
            time.sleep(0.3)
        raise AssertionError(f"task {tid} did not end")

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            self.p.wait(15)


@linux
def test_a_worker_killed_by_its_limit_fails_only_its_task(tmp_path):
    _worker_killed_by_its_limit(tmp_path, None)


@linux
def test_a_worker_killed_by_its_limit_under_a_node_limit(tmp_path):
    """The same under a node's 2 h limit: the worker's own 3 s limit, set by its initializer after the pool first
    read the inherited 2 h, is the one its death is measured against."""
    _worker_killed_by_its_limit(tmp_path, NODE_LIMIT_S)


def _worker_killed_by_its_limit(tmp_path, cpu_limit):
    s = Srv(tmp_path, cpu_limit, MACE_GUI_MAX_WORKERS="2", MACE_GUI_TEST_WORKER_RLIMIT_CPU="3")
    try:
        st, a = s.req("test/task", {"job": "test.burn", "seconds": 10, "wait": 0, "title": "burn"})
        st, b = s.req("test/task", {"job": "sleep", "seconds": 4, "wait": 0, "title": "sleep"})
        ta, tb = s.wait_task(a["task"]["id"]), s.wait_task(b["task"]["id"])
        assert ta["state"] == "failed" and "CPU-time limit" in ta["error"] and "stopped the task" in ta["error"], ta
        assert tb["state"] == "done", tb
        before = s.req("test/pool")[1] if s.req("test/pool")[0] == 200 else None
        st, c = s.req("test/task", {"job": "sleep", "seconds": 0.5, "wait": 0, "title": "after"})
        assert s.wait_task(c["task"]["id"])["state"] == "done"
        rep = s.req("resources")[1]["pool"]
        assert rep["broken"] >= 1 and rep["executors_started"] >= 2
    finally:
        s.stop()


@linux
def test_an_idle_pool_past_60_percent_starts_fresh_workers(tmp_path):
    _idle_pool_past_60_percent(tmp_path, None)


@linux
def test_an_idle_pool_past_60_percent_under_a_node_limit(tmp_path):
    """The same when the workers' own limit is finite (a node's 2 h): the pool still checks their use each time."""
    _idle_pool_past_60_percent(tmp_path, NODE_LIMIT_S)


def _idle_pool_past_60_percent(tmp_path, cpu_limit):
    # The server's own fake limit is 6 s too. Started as on CI's runner, with no math-library thread variable
    # (common 5.3 b: the test sets that fact itself; a dev node's profile or a test runner may set them): on a
    # 192-core node numpy's OpenBLAS threads, one per core, spun 7.7 CPU-s in the server at its start and it
    # stopped itself (past 97 % of 6 s) during the first task, ConnectionResetError (F2-CPULIMIT).
    s = Srv(tmp_path, cpu_limit, unset=MATH_THREAD_VARS, MACE_GUI_MAX_WORKERS="1", MACE_GUI_TEST_CPU_LIMIT_S="6")
    try:
        st, a = s.req("test/task", {"job": "test.burn", "seconds": 4, "wait": 0})
        t = s.wait_task(a["task"]["id"])
        assert t["state"] == "done"
        pids1 = set(s.req("resources")[1]["pool"]["pids"])
        st, b = s.req("test/task", {"job": "sleep", "seconds": 0.3, "wait": 0})
        assert s.wait_task(b["task"]["id"])["state"] == "done"
        rep = s.req("resources")[1]["pool"]
        assert rep["recycled"] == 1 and not (set(rep["pids"]) & pids1), rep
        assert rep["alive"] <= 1
    finally:
        s.stop()


def _threads(pid):
    return len(os.listdir(f"/proc/{pid}/task"))


@linux
def test_the_server_s_math_libraries_start_one_thread(tmp_path):
    """The server runs no math of its own beyond small arrays (heavy work goes to the pool, one thread per worker):
    its numpy starts no thread per core, which would spin CPU time against a node's per-process limit (F2-CPULIMIT:
    7.7 CPU-s at the start on a 192-core node), whether or not the thread variables are set."""
    counts, used = {}, {}
    for how, kw in (("unset", {"unset": MATH_THREAD_VARS}), ("one", {k: "1" for k in MATH_THREAD_VARS})):
        (tmp_path / how).mkdir()
        s = Srv(tmp_path / how, **kw)
        try:
            assert s.req("info")[0] == 200
            seen = []                       # the fewest of six: a request thread that has not ended yet is not counted
            H._poll(lambda: seen.append(_threads(s.p.pid)) or len(seen) >= 6, 30)
            counts[how], used[how] = min(seen), cpulimit.used(s.p.pid)
        finally:
            s.stop()
    assert counts["unset"] == counts["one"], (counts, used)
    # the server's own setting does not reach its children: the variables are left as they were
    code = ("import os, sys; [os.environ.pop(k, None) for k in %r]; from mace.gui import cli; cli.one_math_thread(); "
            "import numpy; print(sorted(k for k in %r if k in os.environ))" % (MATH_THREAD_VARS, MATH_THREAD_VARS))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(H.MACE_CLI.parent),
                       env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                       timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stdout + r.stderr


_SEEN_AT_IMPORT = """import json, os
json.dump({k: os.environ.get(k) for k in %r}, open(%r, "w"))
"""


def _math_env_at_numpy_import(tmp_path, given):
    """The four thread variables as numpy sees them when it first loads in the server (the helper, then the
    server's own import; a stand-in numpy package records them), and as they are afterwards, for ``given`` set."""
    fake = tmp_path / "fake" / "numpy"
    fake.mkdir(parents=True)
    seen = tmp_path / "seen.json"
    (fake / "__init__.py").write_text(_SEEN_AT_IMPORT % (MATH_THREAD_VARS, str(seen)))
    code = ("import json, os, sys; sys.path.insert(0, %r); from mace.gui import cli; cli.one_math_thread(); "
            "import numpy; print(json.dumps({k: os.environ.get(k) for k in %r}))"
            % (str(fake.parent), MATH_THREAD_VARS))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and k not in MATH_THREAD_VARS}
    env.update(given)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(H.MACE_CLI.parent),
                       env=env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(seen.read_text()), json.loads(r.stdout.strip().splitlines()[-1])


def test_a_thread_setting_of_the_user_reaches_the_server_s_numpy(tmp_path):
    """F456-V2F-9: the helper sets nothing when the user has set any of the four variables (the user's
    OMP_NUM_THREADS=8 alone gave the server's OpenBLAS 1 thread: the helper's OPENBLAS_NUM_THREADS=1 is read
    first); with none set, numpy loads with all four at 1. Afterwards the environment is as it was either way."""
    none = dict.fromkeys(MATH_THREAD_VARS)
    (tmp_path / "a").mkdir()
    at_import, after = _math_env_at_numpy_import(tmp_path / "a", {"OMP_NUM_THREADS": "8"})
    assert at_import == {**none, "OMP_NUM_THREADS": "8"}, at_import
    assert after == {**none, "OMP_NUM_THREADS": "8"}, after
    (tmp_path / "b").mkdir()
    at_import, after = _math_env_at_numpy_import(tmp_path / "b", {})
    assert at_import == dict.fromkeys(MATH_THREAD_VARS, "1"), at_import
    assert after == none, after


def test_the_server_s_openblas_runs_the_user_s_thread_count(tmp_path):
    """The verifier's case (F456-V2F-9) where numpy is an OpenBLAS build and threadpoolctl is installed: with
    OMP_NUM_THREADS=8 alone in the server's environment its OpenBLAS runs 8 threads; with none of the four, 1."""
    pytest.importorskip("threadpoolctl")
    code = ("import json, sys; from mace.gui import cli; cli.one_math_thread(); import numpy, threadpoolctl; "
            "print(json.dumps([p['num_threads'] for p in threadpoolctl.threadpool_info() "
            "if p.get('internal_api') == 'openblas']))")
    got = {}
    for how, given in (("omp8", {"OMP_NUM_THREADS": "8"}), ("none", {})):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and k not in MATH_THREAD_VARS}
        env.update(given)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           cwd=str(H.MACE_CLI.parent), env=env, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        got[how] = json.loads(r.stdout.strip().splitlines()[-1])
    if not got["none"]:
        pytest.skip("numpy here is not an OpenBLAS build")
    if (os.cpu_count() or 1) < 8:
        pytest.skip("fewer than 8 CPUs: OpenBLAS caps its threads at the CPU count")
    assert got == {"omp8": [8] * len(got["omp8"]), "none": [1] * len(got["none"])}, got


@linux
def test_the_server_stops_cleanly_near_its_own_limit(tmp_path):
    s = Srv(tmp_path, MACE_GUI_TEST_CPU_LIMIT_S="12")
    try:
        cache = list((tmp_path / "tmp").glob("mace_gui_cache_*"))
        state = list((tmp_path / "run").glob("mace-gui-*.json"))
        assert cache and state
        used = s.req("test/burn-server", {"seconds": 0.1})[1]["cpu"]
        s.req("test/burn-server", {"seconds": max(0.1, 6.5 - used)})                  # past 50 %
        time.sleep(2.5)
        st, info = s.req("info")
        assert info["cpu_limit_s"] == 12 and info["cpu"]["level"] in ("chip", "warn"), info["cpu"]
        s.req("test/burn-server", {"seconds": 12 * 0.82 - info["cpu"]["used_s"] + 0.2})  # past 80 %
        time.sleep(2.5)
        assert s.req("info")[1]["cpu"]["level"] == "warn"
        try:
            s.req("test/burn-server", {"seconds": 12 * 0.98 - s.req("info")[1]["cpu"]["used_s"] + 0.3}, timeout=30)
        except (OSError, http.client.HTTPException):     # the server stops during this request: cut short either way
            pass
        s.p.wait(15)
        assert s.p.returncode == 0
        time.sleep(0.3)
        assert any("stopped before this node's CPU-time limit (0 min per process)" in ln for ln in s.lines), s.lines[-4:]
        assert not list((tmp_path / "tmp").glob("mace_gui_cache_*")) and not list((tmp_path / "run").glob("*.json"))
    finally:
        s.stop()


class _FakeWorker:
    def __init__(self, pid):
        self.pid, self.socket_path, self.hello, self.killed = pid, "/nonexistent", {"op": "hello"}, False

    def alive(self):
        return not self.killed

    def kill(self):
        self.killed = True

    def close(self):
        pass


@linux
def test_ml_worker_restarts_before_the_limit(monkeypatch):
    """A burning stand-in process plays the ML worker: past 60 % of the
    (fake) limit, or when the next Clean could cross 90 %, acquire() starts a
    new worker first (cpu_restarts)."""
    from mace.gui import mlip_host
    monkeypatch.setenv("MACE_GUI_TEST_HOOKS", "1")
    monkeypatch.setenv("MACE_GUI_TEST_CPU_LIMIT_S", "4")
    burner = subprocess.Popen([sys.executable, "-c", "import time\nend=time.process_time()+2.8\n"
                                                     "while time.process_time()<end: pass\ntime.sleep(60)"])
    try:
        # until the stand-in has used its 2.8 CPU-s (a fixed 3.5 s of wall was too short on a loaded node:
        # cpu_restarts stayed 0, F2-CPULIMIT)
        assert H._poll(lambda: (cpulimit.used(burner.pid) or 0) >= 2.79, 120), cpulimit.used(burner.pid)
        host = mlip_host.MlipHost()
        host.worker, host.model_id = _FakeWorker(burner.pid), "m"
        monkeypatch.setattr(host, "_ping", staticmethod(lambda w, timeout=5.0: True))
        new = []

        class FakeWP:
            def __init__(self, *a, **k):
                self.pid, self.socket_path, self.hello = os.getpid(), "/nonexistent", {"op": "hello"}
                new.append(self)

            def alive(self):
                return True

            def kill(self):
                pass

            def close(self):
                pass
        from mace.preopt import detect, mlip_client, proc, registry
        monkeypatch.setattr(mlip_client, "WorkerProcess", FakeWP)
        monkeypatch.setattr(registry, "get", lambda mid, scope=None: {"id": mid})     # (scope: 1.1.6, mace calc)
        monkeypatch.setattr(detect, "configured_python", lambda model=None: sys.executable)
        monkeypatch.setattr(detect, "weights_status", lambda m: {"status": "bundled"})
        monkeypatch.setattr(proc, "mem_available_gb", lambda: 16.0)

        class Task:
            id, cancel_requested, message, log = "t1", False, "", ""
            payload = {"time_limit": 0}
        t = Task()
        release = host.acquire(t, "m", 1)
        assert host.cpu_restarts == 1 and len(new) == 1 and "CPU-time limit" in t.message
        assert t.payload["mlip_lease"]["pid"] == os.getpid()
        release()
        # the fresh worker (this test process, a little CPU) is reused, unless a run could cross 90 %
        t2 = Task()
        t2.payload = {"time_limit": 0}
        host.acquire(t2, "m", 1)()
        assert host.cpu_restarts == (2 if cpulimit.used(os.getpid()) >= 2.4 else 1)
        assert host.report()["cpu_restarts"] == host.cpu_restarts
    finally:
        burner.kill()
        burner.wait(5)
