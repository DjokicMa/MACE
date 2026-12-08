"""F456-90: a browser run that dies leaves no driver and no browser process behind.

A test process starts a browser through the harness (guiharness.browser), then is killed with SIGKILL, so no
teardown runs (a run killed by a timeout, the OOM killer or a lost node). Every process it started (the driver,
the browser and the browser's helpers, found by their parent links in /proc before the kill) must be gone a few
seconds later. Before the fix the driver and the browser outlived the run (dev-amd20: a chromedriver with its
Chrome tree and two crashpad handlers, and a geckodriver, 20.6 h old; ledger 2026-11-19)."""
import os
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
HERE = Path(__file__).resolve().parent

CHILD = r"""
import os, signal, sys
sys.path.insert(0, sys.argv[1])
import guiharness as H
try:
    drv = H.browser(sys.argv[2])
except BaseException as exc:               # pytest.skip / pytest.fail outside pytest: say why, end
    print("NOBROWSER", type(exc).__name__, exc, flush=True)
    sys.exit(3)
drv.get("about:blank")
print("READY", flush=True)
signal.pause()                             # until the test kills this process
"""


def _stat(pid):
    """(ppid, starttime) of a live process, or None (fields 4 and 22 of /proc/<pid>/stat)."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    rest = raw[raw.rindex(")") + 2:].split()
    if rest[0] == "Z":                     # a zombie has ended; only its parent's wait is missing
        return None
    return int(rest[1]), int(rest[19])


def _name(pid):
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return "?"


def descendants(root):
    """{(pid, starttime): name} of every live process under `root` (the start time tells a reused pid apart),
    and the crash handlers Chrome names with --crashpad-handler-pid=<pid>: a handler leaves the tree at once (it
    is started detached, its parent is init), and dev-amd20's orphans held two of them."""
    kids = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            st = _stat(int(d.name))
            if st:
                kids.setdefault(st[0], []).append((int(d.name), st[1]))
    out, todo = {}, [root]
    while todo:
        for pid, start in kids.get(todo.pop(), []):
            out[(pid, start)] = _name(pid)
            todo.append(pid)
    for pid, _ in list(out):
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()       # Chrome rewrites its children's into one string
        except OSError:
            continue
        for h in {int(x) for x in re.findall(rb"--crashpad-handler-pid=(\d+)", raw)}:
            st = _stat(h)
            if st:
                out[(h, st[1])] = _name(h)
    return out


def _pidfd_open(pid):
    """os.pidfd_open, or its system call (434 on every Linux architecture) where Python was built without it
    (the conda Pythons of the workstation and HPCC: their glibc headers predate it; the kernels have it)."""
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(434, pid, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return fd


def _pidfd_kill(fd):
    """SIGKILL to the process behind a pidfd (pidfd_send_signal, system call 424)."""
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(fd, signal.SIGKILL)
        return
    import ctypes
    if ctypes.CDLL(None, use_errno=True).syscall(424, fd, int(signal.SIGKILL), None, 0) < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))


def _pidfd_ok():
    try:
        os.close(_pidfd_open(os.getpid()))
        return True
    except (OSError, AttributeError):
        return False


def pidfds(procs):
    """{pidfd: "name pid"} for each process of `procs` still running: a pidfd names that very process (never a
    later one with its pid) and becomes readable when it ends, so the waits below need no sleep."""
    out = {}
    for (pid, start), name in procs.items():
        try:
            fd = _pidfd_open(pid)
        except OSError:
            continue
        if (_stat(pid) or (0, None))[1] == start:
            out[fd] = f"{name} {pid}"
        else:
            os.close(fd)
    return out


def wait_ended(fds, seconds):
    """The entries of `fds` whose process is still running after at most `seconds`."""
    left, end = dict(fds), time.monotonic() + seconds
    while left and time.monotonic() < end:
        poll = select.poll()
        for fd in left:
            poll.register(fd, select.POLLIN)
        for fd, _ in poll.poll(max(1, int((end - time.monotonic()) * 1000))):
            left.pop(fd, None)
    return left


def end_all(fds):
    """This test's own leftovers only, each by its pidfd; then the pidfds are closed."""
    for fd in fds:
        try:
            _pidfd_kill(fd)
        except OSError:
            pass
        os.close(fd)


@pytest.mark.skipif(not Path("/proc/self/stat").is_file() or not _pidfd_ok(),
                    reason="reads the process table in /proc and waits on pidfds (Linux)")
@pytest.mark.parametrize("name", ["firefox", "chromium"])
def test_a_killed_run_leaves_no_driver_or_browser(name):
    p = subprocess.Popen([sys.executable, "-c", CHILD, str(HERE), name], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    fds = {}
    try:
        lines = []
        for line in p.stdout:
            lines.append(line)
            if line.startswith(("READY", "NOBROWSER")):
                break
        if not lines or not lines[-1].startswith("READY"):
            p.kill()
            p.wait(10)
            if lines and lines[-1].startswith("NOBROWSER Skipped"):
                pytest.skip(lines[-1].split(" ", 2)[-1].strip())
            pytest.fail("the browser did not start:\n" + "".join(lines[-40:]), pytrace=False)
        tree = descendants(p.pid)
        fds = pidfds(tree)
        driver = "geckodriver" if name == "firefox" else "chromedriver"
        assert any(n.startswith(driver) for n in tree.values()), tree
        os.kill(p.pid, signal.SIGKILL)         # no teardown runs, as in a killed or crashed run
        p.wait(10)
        left = wait_ended(fds, 20)
        assert not left, (f"{len(left)} of the run's {len(fds)} processes outlived it: "
                          + ", ".join(sorted(left.values())))
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(10)
        end_all(fds)


def _group(pgid):
    """{(pid, starttime): name} of the live processes of process group `pgid` (field 5 of /proc/<pid>/stat)."""
    out = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                raw = (d / "stat").read_text()
            except OSError:
                continue
            rest = raw[raw.rindex(")") + 2:].split()
            if rest[0] != "Z" and int(rest[2]) == pgid:
                out[(int(d.name), int(rest[19]))] = _name(int(d.name))
    return out


@pytest.mark.skipif(not Path("/proc/self/stat").is_file() or not _pidfd_ok(),
                    reason="reads the process table in /proc and waits on pidfds (Linux)")
@pytest.mark.parametrize("name", ["firefox", "chromium"])
def test_quit_ends_the_drivers_whole_process_group(name):
    """The teardown path: quit() leaves nothing of the driver's group (the browser's helpers, the reaper)."""
    drv = H.browser(name)
    fds = {}
    try:
        pgid = os.getpgid(drv.service.process.pid)
        assert pgid != os.getpgid(0)                 # a group of its own, not the test process's
        fds = pidfds(_group(pgid))
        assert fds
        drv.quit()
        drv = None
        left = wait_ended(fds, 15)
        assert not left, sorted(left.values())
    finally:
        if drv is not None:
            drv.quit()
        end_all(fds)


SESSION_DAEMONS = {"dbus-daemon", "dbus-launch", "gvfsd", "xdg-permission-", "xdg-desktop-por", "gnome-keyring-d",
                   "at-spi-bus-laun", "at-spi2-registr", "dconf-service"}
QUIT_CHILD = r"""
import sys
sys.path.insert(0, sys.argv[1])
import guiharness as H
try:
    drv = H.browser(sys.argv[2])
except BaseException as exc:
    print("NOBROWSER", type(exc).__name__, exc, flush=True)
    sys.exit(3)
drv.get("about:blank")
drv.quit()
"""


def _marked(mark):
    """(pid, name) of every process of this user whose environment holds `mark` (unreadable ones are not ours)."""
    found = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/environ", "rb") as fh:
                if mark.encode() not in fh.read():
                    continue
            found.append((int(p), _name(int(p))))
        except OSError:
            pass
    return found


@pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="needs /proc (Linux)")
@pytest.mark.parametrize("name", ["firefox", "chromium"])
def test_a_browser_session_leaves_no_session_bus_behind(name):
    """A browser started where no session bus is (wsbox's empty environment, a CI runner: no
    DBUS_SESSION_BUS_ADDRESS, no XDG_RUNTIME_DIR) must not autolaunch one: the bus (`dbus-daemon --fork`) and what
    it activates (gvfsd, the portals, the keyring) leave the driver's process group, outlive the run and hold the
    account's threads (F456-109: 843 such processes, 2,639 threads, on dev-amd24 on 2026-11-20). Every process the
    session started carries a mark in its environment; after the browser has quit none may be left."""
    import uuid
    mark = f"MACE_ORPHAN_MARK={uuid.uuid4().hex}"
    env = {k: v for k, v in os.environ.items() if k not in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR")}
    env["MACE_ORPHAN_MARK"] = mark.split("=", 1)[1]
    p = subprocess.run([sys.executable, "-c", QUIT_CHILD, str(HERE), name], env=env, capture_output=True, text=True,
                       timeout=180)
    # the harness's own rule, as in the killed-run case above: a browser it cannot start is a skip (CI's unit jobs
    # install no selenium) or, under MACE_GUI_REQUIRE_BROWSER=1, a failure ("NOBROWSER Failed" reaches the assert)
    if p.returncode == 3 and p.stdout.startswith("NOBROWSER Skipped"):
        pytest.skip(p.stdout.split(" ", 2)[-1].strip())
    assert p.returncode == 0, p.stdout + p.stderr
    left = [(pid, n) for pid, n in _marked(mark) if pid != os.getpid()]
    for pid, _ in left:                    # never leave them, red or green
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    assert not [x for x in left if x[1] in SESSION_DAEMONS], f"left behind: {left}"
    assert not left, f"left behind: {left}"
