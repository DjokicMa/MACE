"""Shared plumbing for the GUI's browser tests and benchmarks: start the real
`mace gui` entry point on a copy of examples/gui (with its own
XDG_CONFIG_HOME, so nothing touches ~/.config), and a headless Firefox."""
import contextlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MACE_CLI = REPO_ROOT / "mace_cli"
EXAMPLES = REPO_ROOT / "examples" / "gui"
TOKEN = "gui-test-token-0001"
# the printed URL: http://127.0.0.1:<port>/s/<session path>/?login=<one-time code>; the base keeps the path
# a test that shows a structure: the server reads structures with ase
needs_ase = pytest.mark.skipif(importlib.util.find_spec("ase") is None,
                               reason="ase is not installed (the server reads the structures with it)")
URL_RE = r"(http://127\.0\.0\.1:\d+/s/[A-Za-z0-9_-]+/)\?(?:login|token)="


# The folders and files MACE writes that a variable of the runner's environment can name: the config folder (its
# licenses/ hold the academic acknowledgments), the GUI's state and File History, the queue's state, a workflow's
# context and database, the GUI's restart file. A test's server and children write under the test's xdg instead
# (Marcus 19a: an acknowledgment only in a scratch test HOME); a test that wants its own folder passes it in **extra.
RUNNER_FOLDERS = ("MACE_CONFIG_DIR", "MACE_GUI_STATE_DIR", "MACE_GUI_HISTORY_DIR", "MACE_QUEUE_STATE_DIR",
                  "MACE_CONTEXT_DIR", "MACE_DB_PATH", "MACE_GUI_RESTART_FILE")


def runner_ack_dir(environ=None) -> Path:
    """Where the product records an acknowledgment for `environ` (mace.utils.license_ack.ack_dir's rule:
    MACE_CONFIG_DIR, else $XDG_CONFIG_HOME/mace, else ~/.config/mace; then licenses/)."""
    e = os.environ if environ is None else environ
    base = e.get("MACE_CONFIG_DIR") or os.path.join(e.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"),
                                                    "mace")
    return Path(base) / "licenses"


def acknowledgments(folder) -> dict:
    """{name: (size, mtime_ns)} of the *.json files in `folder` (stat only: nothing is read)."""
    try:
        return {p.name: (s.st_size, s.st_mtime_ns) for p in Path(folder).glob("*.json") for s in [p.stat()]}
    except OSError:
        return {}


# read when the harness loads (at collection), before tests/conftest.py points XDG_CONFIG_HOME at a test's folder
RUNNER_ACK_DIR = runner_ack_dir()
RUNNER_ACKS = acknowledgments(RUNNER_ACK_DIR)


def check_runner_config():
    """The guard (19a): the runner's own config folder has gained or changed no acknowledgment since the harness
    loaded. Checked before every server or child a test starts (env) and when a test's server has ended."""
    now = acknowledgments(RUNNER_ACK_DIR)
    gained = sorted(n for n, s in now.items() if RUNNER_ACKS.get(n) != s)
    assert not gained, (f"the runner's config folder {RUNNER_ACK_DIR} gained or changed {', '.join(gained)} while "
                        "GUI tests ran: a test records an acknowledgment in its own xdg only (Marcus 19a)")


def env(xdg: Path, **extra):
    check_runner_config()
    # the user's own xtb, ML interpreter and weights never leak into a test's server (a test passes its own)
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_XTB", "MACE_MLIP_PYTHON",
                      "MACE_MLIP_DIR", "MACE_MLIP_NO_DOWNLOAD", "MACE_GUI_TOKEN", "MACE_GUI_PORT")}
    # the user's cache folder too (provenance sidecars): never the real ~/.cache
    # stdout is a pipe here: MACE_GUI_PRINT_TOKEN keeps the token in the printed URL
    # File History (XDG_STATE_HOME) too: a test's saves never reach ~/.local/state; nor the other RUNNER_FOLDERS
    for k in RUNNER_FOLDERS:
        e.pop(k, None)
    # the user data folder (XDG_DATA_HOME) is each app's own too: two apps of one run never share what MACE keeps
    # there (the Trash when $SCRATCH is not a folder, the example suite's copy, the Builder's tools and environments,
    # the ML potentials' environment and models, Quantum ESPRESSO's pseudopotentials); a test passes its own in extra
    e.update(PYTHONDONTWRITEBYTECODE="1", XDG_CONFIG_HOME=str(xdg), XDG_CACHE_HOME=str(Path(xdg) / "cache"),
             XDG_STATE_HOME=str(Path(xdg) / "state"), XDG_DATA_HOME=str(Path(xdg) / "data"), MACE_GUI_PRINT_TOKEN="1",
             # 1.1.6: every Inspector control shows (Advanced) unless a test picks Basic itself
             MACE_GUI_INSPECTOR_TIER="advanced")
    e.update(extra)
    return e


def die_with_pytest():
    """preexec_fn for a test's server: SIGTERM when the pytest process that
    started it dies (Linux), so a killed test run leaves no server behind."""
    try:
        import ctypes
        import signal as _signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(_signal.SIGTERM), 0, 0, 0)   # PR_SET_PDEATHSIG
    except Exception:
        pass


def group_service(cls, **kw):
    """Selenium's driver Service `cls` whose driver runs in a process group of its own (the browser and its
    helpers are in it too). A reaper in the group (sh and cat on a pipe from this process) kills the whole
    group when this process ends in any way (a SIGKILL, a crash, a timeout); stop() (quit, or a failed start)
    kills it at once. Without it a run that dies leaves its drivers and browsers behind (F456-90). Where no session
    bus is (no DBUS_SESSION_BUS_ADDRESS: wsbox, a CI runner), the browser must not autolaunch one: that bus
    daemonizes out of the group with gvfsd, the portals and the keyring it activates, and all of them outlive the run
    (F456-109: 843 such processes on dev-amd24). "disabled:" is an address GLib and libdbus refuse, so neither starts
    a bus; a user's own session bus is kept."""
    env = dict(os.environ if kw.get("env") is None else kw["env"])
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", "disabled:")
    kw["env"] = env
    if os.name != "posix":
        return cls(**kw)
    r, w = os.pipe()
    try:
        # the reaper leads the group, so its id is never reused while a member lives; kill 0 = the whole group
        reaper = subprocess.Popen(["/bin/sh", "-c", "cat > /dev/null; kill -KILL 0"], stdin=r,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_group_kw(0))
    finally:
        os.close(r)
    try:
        svc = cls(popen_kw=_group_kw(reaper.pid), **kw)
    except BaseException:
        _end_group(reaper, w)
        raise
    stop, ended = svc.stop, []

    def stop_group():
        try:
            stop()
        finally:
            if not ended:
                ended.append(1)
                _end_group(reaper, w)
    svc.stop = stop_group
    return svc


def _group_kw(pgid):
    """Popen arguments that put the child in process group `pgid` (0: a new group led by the child)."""
    if sys.version_info >= (3, 11):
        return {"process_group": pgid}
    return {"preexec_fn": lambda: os.setpgid(0, pgid)}


def _end_group(reaper, w):
    os.close(w)                     # the reaper's cat ends: it kills what is left of the group, then itself
    try:
        reaper.wait(10)
    except subprocess.TimeoutExpired:
        os.killpg(reaper.pid, 9)
        reaper.wait(5)


class ServerProcess(subprocess.Popen):
    """A test's `mace gui` server. Teardown never hangs a CI runner: after
    terminate(), a wait() that times out kills the server's whole session (it
    and its pool workers) and waits again. Started in its own session."""

    _terminated = False
    _checked = False

    def terminate(self):
        self._terminated = True
        super().terminate()

    def wait(self, timeout=None):
        rc = self._wait_or_kill(timeout)
        if not self._checked:           # once, when the server has ended: the last writes of a test's server too
            self._checked = True
            check_runner_config()
        return rc

    def _wait_or_kill(self, timeout):
        try:
            return super().wait(timeout)
        except subprocess.TimeoutExpired:
            if not self._terminated:
                raise
            try:
                os.killpg(self.pid, 9)
            except (ProcessLookupError, PermissionError):
                self.kill()
            return super().wait(5)


class RemoteServer:
    """MACE_GUI_E2E_BASE: a server someone else started (an HPCC dev node behind
    an ssh tunnel). Nothing to start or stop here."""
    pid = -1

    def terminate(self):
        pass

    def kill(self):
        pass

    def send_signal(self, sig):
        pass

    def wait(self, timeout=None):
        return 0


REMOTE = os.environ.get("MACE_GUI_E2E_BASE", "").strip()


def remote():
    """True when the tests drive a remote server (MACE_GUI_E2E_BASE)."""
    return bool(REMOTE)


def local_only(reason="reads the server's files"):
    """Skip a test that needs the server's disk when the server is remote."""
    if remote():
        pytest.skip(f"MACE_GUI_E2E_BASE: {reason}")


def start_server(root: Path, xdg: Path, port: int = 0, token: str = TOKEN, **extra):
    """Returns (process, base URL, seconds until the URL was printed).
    With MACE_GUI_E2E_BASE=<url> (and MACE_GUI_E2E_TOKEN) the remote server
    at that base is used instead: the folder it serves must hold the same
    files the test copies (the HPCC check copies them there)."""
    if REMOTE:
        global TOKEN
        TOKEN = os.environ.get("MACE_GUI_E2E_TOKEN", TOKEN)
        return RemoteServer(), REMOTE.rstrip("/") + "/", 0.0
    t0 = time.perf_counter()
    proc = ServerProcess(
        [sys.executable, str(MACE_CLI), "--no-banner", "gui", "--dir", str(root),
         "--port", str(port), "--token", token],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env(xdg, **extra), start_new_session=True, preexec_fn=die_with_pytest)
    lines = []
    for _ in range(40):
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        m = re.search(URL_RE, line)
        if m:
            return proc, m.group(1), time.perf_counter() - t0
    proc.kill()
    raise AssertionError("server did not print its URL:\n" + "".join(lines))


def examples_copy(tmp: Path) -> Path:
    root = tmp / "demo"
    shutil.copytree(EXAMPLES, root)
    return root


MESA_EGL = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"


def software_gl_env():
    """Environment for a browser that must not touch a GPU (spec section 9:
    GPU0 drives the display, GPU1 trains models). Mesa's llvmpipe does the
    WebGL, so 3Dmol still renders, on the CPU."""
    e = dict(os.environ)
    e.update(MOZ_HEADLESS="1", LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe",
             __GLX_VENDOR_LIBRARY_NAME="mesa", CUDA_VISIBLE_DEVICES="")
    if os.path.exists(MESA_EGL):  # glvnd would otherwise pick NVIDIA's EGL first
        e["__EGL_VENDOR_LIBRARY_FILENAMES"] = MESA_EGL
    return e


REQUIRE = "MACE_GUI_REQUIRE_BROWSER"


def _unavailable(reason):
    """A browser this test needs is missing: skip, or fail under
    MACE_GUI_REQUIRE_BROWSER=1 (the CI smoke job, so a broken browser setup
    is never a silent pass)."""
    if os.environ.get(REQUIRE) == "1":
        pytest.fail(f"browser required ({REQUIRE}=1): {reason}", pytrace=False)
    pytest.skip(reason)


def _selenium():
    try:
        from selenium import webdriver
    except ImportError:
        _unavailable("selenium is not installed (pip install -r requirements-gui-test.txt)")
    return webdriver


SOFTWARE_GL = ("swiftshader", "llvmpipe", "softpipe")


def check_software_gl(drv):
    """The page's WebGL renderer must be a software one (never a GPU). Under
    MACE_GUI_REQUIRE_BROWSER=1 anything else, or no WebGL, fails; otherwise
    it only warns."""
    name = webgl_renderer(drv)
    ok = bool(name) and any(k in name.lower() for k in SOFTWARE_GL)
    if not ok:
        msg = f"the browser's WebGL renderer is {name!r}, not software GL (SwiftShader or llvmpipe)"
        if not name and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            # headless Firefox on Linux creates no WebGL context without a display
            msg += "; there is no X display: run the tests under xvfb-run -a"
        if os.environ.get(REQUIRE) == "1":
            drv.quit()
            pytest.fail(msg, pytrace=False)
        import warnings
        warnings.warn(msg)
    return name


def firefox(width=1280, height=800, download_dir=None, env=None, prefs=None):
    """A headless Firefox that renders WebGL in software (llvmpipe);
    downloads land in ``download_dir`` without asking, when given. ``env``
    replaces the software-GL environment (the opt-in GPU1 bench: headful,
    PRIME offload)."""
    webdriver = _selenium()
    from selenium.webdriver.firefox.service import Service
    if shutil.which("firefox") is None and not os.environ.get("MACE_GUI_FIREFOX"):
        _unavailable("Firefox is not installed")
    opts = webdriver.FirefoxOptions()
    if env is None:
        opts.add_argument("-headless")
    opts.add_argument(f"--width={width}")
    opts.add_argument(f"--height={height}")
    opts.set_preference("gfx.webrender.software", True)
    opts.set_preference("layers.acceleration.disabled", True)
    for k, v in (prefs or {}).items():       # e.g. ui.prefersReducedMotion
        opts.set_preference(k, v)
    if download_dir is not None:
        opts.set_preference("browser.download.folderList", 2)
        opts.set_preference("browser.download.dir", str(download_dir))
        opts.set_preference("browser.download.useDownloadDir", True)
        opts.set_preference("browser.download.always_ask_before_handling_new_types", False)
        opts.set_preference("browser.helperApps.neverAsk.saveToDisk",
                            "image/png,application/octet-stream,chemical/x-cif,chemical/x-xyz,text/plain")
        opts.set_preference("browser.download.alwaysOpenPanel", False)
    if os.environ.get("MACE_GUI_FIREFOX"):
        opts.binary_location = os.environ["MACE_GUI_FIREFOX"]
    if os.environ.get(REQUIRE) == "1":
        # a CI runner without a GPU: let Firefox use WebGL on its software rasterizer
        opts.set_preference("webgl.force-enabled", True)
    service = group_service(Service, env=software_gl_env() if env is None else env)
    try:
        drv = webdriver.Firefox(options=opts, service=service)
    except Exception as exc:  # no geckodriver and no network for Selenium Manager
        with contextlib.suppress(Exception):
            service.stop()
        _unavailable(f"cannot start headless Firefox: {exc}")
    set_viewport(drv, width, height)
    if env is None and not (prefs or {}).get("webgl.disabled"):
        drv.get("about:blank")
        check_software_gl(drv)
    return drv


CHROME_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "brave-browser", "brave")


def _major(text):
    import re as _re
    m = _re.search(r"(\d+)\.\d+", text or "")
    return int(m.group(1)) if m else None


def _driver_log(path, lines=20):
    """For a failed session start: the driver log's path and its last `lines` lines."""
    try:
        with open(path, errors="replace") as fh:
            tail = fh.read().splitlines()[-lines:]
    except OSError as exc:
        return f"\nchromedriver log {path}: {type(exc).__name__}"
    return f"\nchromedriver log {path}, its last {len(tail)} lines:\n" + "\n".join(tail)


def chromium(width=1280, height=800, download_dir=None, args=()):
    """A headless Chromium-family browser with software WebGL (SwiftShader,
    never a GPU): Chrome, Chromium or Brave from PATH or MACE_GUI_CHROME; the
    driver from MACE_GUI_CHROMEDRIVER, else chromedriver on PATH, else
    Selenium Manager (which also fetches Chrome for Testing when no browser
    is installed). Brave needs a chromedriver of its Chromium major version:
    a mismatch is named."""
    webdriver = _selenium()
    from selenium.webdriver.chrome.service import Service
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in CHROME_NAMES if shutil.which(n)), None)
    opts = webdriver.ChromeOptions()
    for a in ("--headless=new", "--disable-gpu", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
              f"--window-size={width},{height}", "--no-first-run", "--no-default-browser-check", *args):
        opts.add_argument(a)
    if binary:
        opts.binary_location = binary
    if download_dir is not None:
        opts.add_experimental_option("prefs", {"download.default_directory": str(download_dir),
                                               "download.prompt_for_download": False,
                                               "profile.default_content_setting_values.automatic_downloads": 1})
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    if driver and binary:
        try:
            bv = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30).stdout
            dv = subprocess.run([driver, "--version"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            _unavailable(f"cannot run {binary} or {driver}: {exc}")
        if _major(bv) is not None and _major(dv) is not None and _major(bv) != _major(dv):
            _unavailable(f"chromedriver {dv.strip()!r} does not match the browser {bv.strip()!r} (major versions differ); "
                         "set MACE_GUI_CHROMEDRIVER to a chromedriver of the browser's major version")
    # chromedriver's own log, in a folder of its own under the temporary folder: a session that does not start names
    # it and its last lines (F3-CHROME-DIAG: one "chrome not reachable" under -n 3 kept no driver log); a session that
    # starts removes it when its driver stops
    logdir = tempfile.mkdtemp(prefix="mace-chromedriver-")
    log = os.path.join(logdir, "chromedriver.log")
    service = group_service(Service, executable_path=driver, env=software_gl_env(), service_args=[f"--log-path={log}"]) \
        if driver else group_service(Service, env=software_gl_env(), service_args=[f"--log-path={log}"])
    try:
        drv = webdriver.Chrome(options=opts, service=service)
    except Exception as exc:
        with contextlib.suppress(Exception):
            service.stop()
        _unavailable(f"cannot start headless Chromium: {exc}{_driver_log(log)}")
    stop = service.stop

    def stop_and_clean():
        try:
            stop()
        finally:
            shutil.rmtree(logdir, ignore_errors=True)
    service.stop = stop_and_clean
    set_viewport(drv, width, height)
    if "--disable-webgl" not in args:
        drv.get("about:blank")
        check_software_gl(drv)
    return drv


def browser(name=None, **kw):
    """firefox() or chromium(): `name`, else MACE_GUI_BROWSER, else Firefox."""
    name = name or os.environ.get("MACE_GUI_BROWSER", "firefox")
    return chromium(**kw) if name.startswith("chrom") else firefox(**kw)


def save_failure(drv, name, server_log=None):
    """On a failure: a screenshot, the page's errors and the server log into
    $MACE_GUI_ARTIFACTS (the CI job uploads it); file names without paths."""
    out = os.environ.get("MACE_GUI_ARTIFACTS")
    if not out:
        return
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:120]
    try:
        drv.save_screenshot(str(d / f"{safe}.png"))
        (d / f"{safe}.errors.json").write_text(json_dumps(drv.execute_script("return window.__maceErrors || []")))
    except Exception:
        pass
    if server_log:
        try:
            (d / f"{safe}.server.log").write_text(server_log)
        except OSError:
            pass


def json_dumps(x):
    import json as _json
    return _json.dumps(x, indent=1, default=str)


def webgl_renderer(drv):
    return drv.execute_script(
        "const c = document.createElement('canvas').getContext('webgl2')"
        " || document.createElement('canvas').getContext('webgl'); if (!c) return '';"
        "const e = c.getExtension('WEBGL_debug_renderer_info');"
        "return String(e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : c.getParameter(c.RENDERER))")


VIEWPORT_JS = ("return [innerWidth, innerHeight, outerWidth, outerHeight, screen.availWidth, screen.availHeight,"
               " !!navigator.webdriver, navigator.userAgent]")
VIEWPORT_SETTLE = 2.0                             # seconds a resized window may take to reach its size


def _headless(drv, outer_width, webdriver, avail_width, agent):
    """A headless browser: Firefox's MOZ_HEADLESS or capability, a headless
    Chromium's user agent, or a screen as wide as the window asked for (headless
    Firefox reports its own window as the screen)."""
    caps = getattr(drv, "capabilities", None) or {}
    return (os.environ.get("MOZ_HEADLESS", "") not in ("", "0") or bool(caps.get("moz:headless"))
            or "Headless" in str(agent or "") or (bool(webdriver) and avail_width == outer_width))


def set_viewport(drv, width, height):
    """Size the window so the page's viewport is width x height. On an http
    page a window that stays more than 1 CSS px short fails the test under a
    headless browser (it has no display limit); under a real display too
    small for the window it skips (fails under MACE_GUI_REQUIRE_BROWSER=1)."""
    drv.set_window_size(width, height)
    if not drv.current_url.startswith("http"):
        return
    w, h = drv.execute_script("return [innerWidth, innerHeight]")
    if (w, h) == (width, height):
        return
    outer = (width + (width - w), height + (height - h))
    look = []

    def reached():
        look[:] = drv.execute_script(VIEWPORT_JS)
        return abs(look[0] - width) <= 1 and abs(look[1] - height) <= 1
    # up to three corrections: a browser's frame around the page may change with the window's size (headless
    # Firefox 158's frame grows by 12 px once the window is taller than its 1366 x 768 virtual screen), so one step
    # can fall short; the exact size is still required at the end
    for _ in range(3):
        drv.set_window_size(*outer)
        if _poll(reached, VIEWPORT_SETTLE):       # a loaded Chromium can apply the size a moment late
            return
        outer = (outer[0] + width - look[0], outer[1] + height - look[1])
    w, h, ow, oh, aw, ah, webdriver, agent = look
    short = f"window reached {w}x{h}, not {width}x{height}"
    if not _headless(drv, outer[0], webdriver, aw, agent) and (width + ow - w > aw or height + oh - h > ah):
        _unavailable(f"the display cannot hold a {width}x{height} viewport (screen {aw}x{ah}, reached {w}x{h})")
    raise AssertionError(short)


def _poll(look, timeout):
    """Call look() every 0.1 s until it answers truthy or `timeout` seconds pass; the last answer."""
    end = time.time() + timeout
    while True:
        r = look()
        if r or time.time() >= end:
            return r
        time.sleep(0.1)


def _swapping(drv, origin):
    """Whether the page is between two documents: no root element yet, not yet parsed, or another document than the
    one `origin` (performance.timeOrigin) named; True also when the page cannot be asked."""
    from selenium.common.exceptions import WebDriverException
    try:
        root, state, now = drv.execute_script(
            "return [!!document.documentElement, document.readyState, performance.timeOrigin]")
    except WebDriverException:
        return True
    return not root or state != "complete" or (origin is not None and now != origin)


#: wait()'s script around the caller's: its answer, or its error with the page's state at that moment (whether there is
#: a root element, the readyState, the document's timeOrigin); a script that answers with a promise is answered when
#: the promise settles, as WebDriver answers a promise returned at the top
_IN_ONE_CALL = ("const no = (e) => [false, String(e), !!document.documentElement, document.readyState, "
                "performance.timeOrigin]; try { const v = (function () {\n",
                "\n}).apply(this, arguments); return v && typeof v.then === 'function' ? v.then((x) => [true, x], no) "
                ": [true, v]; } catch (e) { return no(e); }")


def wait(drv, script, timeout=30, *args):
    """Evaluate `script` every 0.1 s until it answers truthy, and return that answer. It is evaluated at
    least once, also for timeout=0, and once more after the deadline before it gives up (that last
    answer counts); still falsy, it raises AssertionError. A script error raised while the page is between two
    documents (a reload or a navigation: no root element yet, F456-179) counts as "not yet", and at the deadline the
    AssertionError carries its text; a script error on a settled document is raised at once, as before."""
    from selenium.common.exceptions import JavascriptException
    origin = drv.execute_script("return performance.timeOrigin")
    last = []

    def look():
        # the page's state is read in the same call as the script's error: a second call could find the new root
        # already in place and take the error for a settled page's
        try:
            ok, *rest = drv.execute_script(_IN_ONE_CALL[0] + script + _IN_ONE_CALL[1], *args)
        except JavascriptException as exc:          # the script does not parse: its own error, read as before
            if not _swapping(drv, origin):
                raise
            last[:] = [str(exc).splitlines()[0]]
            return None
        if ok:
            return rest[0]
        text, root, state, now = rest
        if root and state == "complete" and now == origin:
            raise JavascriptException(text)
        last[:] = [text]
        return None
    r = _poll(look, timeout)
    if r:
        return r
    raise AssertionError(f"timed out waiting for: {script}" + (f" (last script error, between documents: {last[0]})"
                                                                if last else ""))


# the app's own "ready" mark, read null-safe: right after a navigation the new document may have no root element yet
READY = "const r = document.documentElement; return !!r && r.dataset.appReady === '1'"


def ready(drv, timeout=30):
    """Wait until the app's page has marked itself ready (a load, a reload, a sign-in)."""
    return wait(drv, READY, timeout)


def free_port():
    import socket
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def login_url(base, token=None):
    """A one-time sign-in link, minted with the token in the X-Mace-Token header
    (the token never goes into a URL)."""
    token = token or TOKEN
    import http.client
    import json as _json
    from urllib.parse import urlsplit
    u = urlsplit(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    c.request("POST", u.path + "api/login-code", body="{}", headers={
        "X-Mace-Token": token, "X-Requested-With": "mace-gui", "Content-Type": "application/json"})
    r = c.getresponse()
    code = _json.loads(r.read())["code"]
    c.close()
    return f"{base}?login={code}"


def warm(base, path="structures/MgO.cif", token=None):
    """One structure request in a test's setup, so the server's first open of a structure (the cold import of numpy,
    spglib and ASE it pays under MACE_GUI_NO_WARMUP=1; 0.8-0.9 s on dev-amd24, 30 s and more where the shared file
    system is slow, F456-109) is not paid inside a case's 30 s WebDriver script. tests/gui/test_first_open_cold_e2e.py
    keeps the cold first open as a case of its own. The 600 s bound only stops a hung setup."""
    import http.client
    from urllib.parse import quote, urlsplit
    u = urlsplit(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    try:
        c.request("GET", f"{u.path}api/structure?path={quote(path)}&packed=1",
                  headers={"X-Mace-Token": token or TOKEN, "X-Requested-With": "mace-gui"})
        r = c.getresponse()
        r.read()
        if r.status != 200:
            raise AssertionError(f"warming the server with {path}: HTTP {r.status}")
    finally:
        c.close()


def load(drv, base, token=None):
    drv.get(login_url(base, token or TOKEN))
    ready(drv)


def errors(drv):
    return drv.execute_script("return window.__maceErrors || []")


# ---------------------------------------------------------------- resources
# Spec section 9: a benchmark reports the CPU workers it used, peak RSS and
# per-GPU memory, and must not touch GPU0. All read from /proc and nvidia-smi.

def descendants(pid):
    """Every live process under pid (children, grandchildren, ...)."""
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        try:
            tasks = os.listdir(f"/proc/{p}/task")
        except OSError:
            continue
        for t in tasks:
            try:
                with open(f"/proc/{p}/task/{t}/children") as fh:
                    kids = [int(x) for x in fh.read().split()]
            except OSError:
                kids = []
            out += kids
            todo += kids
    return out


def peak_rss_mb(pid):
    """VmHWM (peak resident set) of one process, in MB; None when it is gone."""
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def pss_mb(pid):
    """Proportional set size in MB: shared pages split between the processes
    sharing them, so a browser's processes add up without double counting."""
    try:
        with open(f"/proc/{pid}/smaps_rollup") as fh:
            for line in fh:
                if line.startswith("Pss:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def gpu_snapshot():
    """{gpu index: memory used MiB} plus [(gpu, pid, MiB)] for every process
    on a GPU; ({}, []) without nvidia-smi."""
    import subprocess as sp
    if shutil.which("nvidia-smi") is None:
        return {}, []
    try:
        mem = sp.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                     capture_output=True, text=True, timeout=10).stdout
        table = sp.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, sp.SubprocessError):
        return {}, []
    used = {int(a): int(b) for a, b in (ln.split(",") for ln in mem.strip().splitlines() if "," in ln)}
    procs = []
    for ln in table.splitlines():
        m = re.match(r"\|\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s+\S+\s+.*?(\d+)MiB\s*\|", ln)
        if m:
            procs.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return used, procs


class ResourceSampler:
    """Samples, in a thread, the processes under the given root pids (server,
    geckodriver and the browser it starts): worker count, peak RSS, and which
    GPUs they appear on; plus the per-GPU memory delta over the run."""

    def __init__(self, interval=0.5):
        import threading
        self.interval, self.roots, self.stop_ev = interval, {}, threading.Event()
        self.max_children, self.rss, self.gpu_pids, self.gpu_max, self.gpu_max_raw = {}, {}, set(), {}, {}
        # a GPU's memory without what other users' listed processes hold (a remote-desktop
        # client or a training job growing during the run is not ours)
        used, procs = gpu_snapshot()
        self.gpu_before_raw = dict(used)
        self.gpu_before = {g: mib - sum(m for gg, _, m in procs if gg == g) for g, mib in used.items()}
        self.thread = threading.Thread(target=self._run, daemon=True)

    def watch(self, name, pid):
        self.roots[name] = pid
        return self

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        while not self.stop_ev.wait(self.interval):
            self.sample()

    def sample(self):
        mine = set()
        for name, pid in list(self.roots.items()):
            kids = descendants(pid)
            self.max_children[name] = max(self.max_children.get(name, 0), len(kids))
            # one process: its own peak; a tree (the browser): the summed PSS now
            total = peak_rss_mb(pid) or 0 if not kids else sum(pss_mb(p) or 0 for p in [pid] + kids)
            self.rss[name] = max(self.rss.get(name, 0), total)
            mine |= {pid, *kids}
        used, procs = gpu_snapshot()
        for g, mib in used.items():
            foreign = sum(m for gg, p, m in procs if gg == g and p not in mine)
            self.gpu_max[g] = max(self.gpu_max.get(g, -10**9), mib - foreign)
            self.gpu_max_raw[g] = max(self.gpu_max_raw.get(g, 0), mib)
        self.gpu_pids |= {(g, p, mib) for g, p, mib in procs if p in mine}

    def stop(self):
        self.stop_ev.set()
        self.thread.join(timeout=5)
        self.sample()
        return {"max_children": self.max_children, "peak_rss_mb": {k: round(v, 1) for k, v in self.rss.items()},
                "gpu_delta_mib": {g: self.gpu_max.get(g, b) - b for g, b in self.gpu_before.items()},
                "gpu_delta_raw_mib": {g: self.gpu_max_raw.get(g, b) - b for g, b in self.gpu_before_raw.items()},
                "gpu_processes_of_ours": sorted(self.gpu_pids)}


# ---------------------------------------------------------------- pointer input (Phase 3)
# Real WebDriver pointer actions (buttons 0 left, 1 middle, 2 right) on the
# structure viewer; offsets are CSS px from the canvas's top left corner.

def viewer_canvas(drv):
    return drv.find_element("css selector", "#viewer-main canvas")


def _offset(drv, el, x, y):
    w, h = el.size["width"], el.size["height"]
    return int(round(x - w / 2)), int(round(y - h / 2))


class _Ticks:
    """Pointer and key actions in step: every pointer action gets a key
    pause in the same tick (and the other way round), so a held modifier is
    still down when the button goes down and up."""

    def __init__(self, drv):
        from selenium.webdriver.common.actions.action_builder import ActionBuilder
        from selenium.webdriver.common.actions.pointer_input import PointerInput
        from selenium.webdriver.common.actions import interaction
        self.ab = ActionBuilder(drv, mouse=PointerInput(interaction.POINTER_MOUSE, "mouse"))
        self.p, self.k = self.ab.pointer_action, self.ab.key_action

    def key_down(self, key):
        self.k.key_down(key); self.p.pause(0)

    def key_up(self, key):
        self.k.key_up(key); self.p.pause(0)

    def move(self, el, x, y, ms=None):
        if ms is None:
            self.p.move_to(el, x, y)
        else:
            self.p.source.create_pointer_move(duration=ms, x=x, y=y, origin=el)
        self.k.pause(0)

    def down(self, button):
        self.p.pointer_down(button); self.k.pause(0)

    def up(self, button):
        self.p.pointer_up(button); self.k.pause(0)

    def perform(self):
        self.ab.perform()


def drag(drv, el, path, button=0, keys=(), steps=6):
    """Press `button` at path[0], move through path (each leg in `steps`), release.
    `keys` are held (Keys.SHIFT, Keys.CONTROL, Keys.ALT) for the whole drag."""
    t = _Ticks(drv)
    x0, y0 = _offset(drv, el, *path[0])
    t.move(el, x0, y0)
    for k in keys:
        t.key_down(k)
    t.down(button)
    last = path[0]
    for p in path[1:]:
        for s in range(1, steps + 1):
            x = last[0] + (p[0] - last[0]) * s / steps
            y = last[1] + (p[1] - last[1]) * s / steps
            t.move(el, *_offset(drv, el, x, y), ms=16)
        last = p
    t.up(button)
    for k in reversed(keys):
        t.key_up(k)
    t.perform()


def click_at(drv, x, y, button=0, keys=(), count=1):
    el = viewer_canvas(drv)
    t = _Ticks(drv)
    t.move(el, *_offset(drv, el, x, y))
    for k in keys:
        t.key_down(k)
    for _ in range(count):
        t.down(button)
        t.up(button)
    for k in reversed(keys):
        t.key_up(k)
    t.perform()


def atom_screen(drv, i):
    return drv.execute_script("return window.__mace.viewport.atomScreen(arguments[0])", i)


def click_atom(drv, i, mods=(), count=1, button=0):
    p = atom_screen(drv, i)
    click_at(drv, p["x"], p["y"], button=button, keys=mods, count=count)


def wheel(drv, x, y, dy):
    from selenium.webdriver.common.action_chains import ActionChains
    from selenium.webdriver.common.actions.wheel_input import ScrollOrigin
    el = viewer_canvas(drv)
    ActionChains(drv).scroll_from_origin(ScrollOrigin.from_element(el, *_offset(drv, el, x, y)), 0, int(dy)).perform()


def hover_at(drv, x, y):
    from selenium.webdriver.common.action_chains import ActionChains
    el = viewer_canvas(drv)
    ActionChains(drv).move_to_element_with_offset(el, *_offset(drv, el, x, y)).perform()


def requests_since(drv, t, pattern=""):
    """Resource Timing entries (name, start, end) started after t (ms) whose URL holds `pattern`."""
    return drv.execute_script("""return performance.getEntriesByType('resource')
        .filter((r) => r.startTime >= arguments[0] && r.name.includes(arguments[1]))
        .map((r) => ({name: r.name, start: r.startTime, end: r.responseEnd}))""", t, pattern)


def now_ms(drv):
    return drv.execute_script("return performance.now()")




# ---------------------------------------------------------------- Phase 4 helpers
class SSE:
    """A raw /api/events reader in a thread: every event as (event, data, t).
    sse_events(base) starts one; .wait(pred) waits for an event matching it."""

    def __init__(self, base, token=TOKEN, interval=0.5):
        import http.client
        import json as _json
        import threading
        from urllib.parse import urlsplit
        u = urlsplit(base)
        self.conn = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
        self.conn.request("GET", f"{u.path}api/events?interval={interval}", headers={"X-Mace-Token": token})
        self.resp = self.conn.getresponse()
        # http.client hands the socket to the response: keep it, to close the stream for real
        self.sock = getattr(getattr(self.resp.fp, "raw", None), "_sock", None)
        self.events, self.closed, self._json = [], False, _json
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        event, data = "message", []
        try:
            while not self.closed:
                line = self.resp.fp.readline()
                if not line:
                    break
                line = line.decode().rstrip("\n")
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[5:].strip())
                elif line == "":
                    if data:
                        try:
                            d = self._json.loads("\n".join(data))
                        except ValueError:
                            d = "\n".join(data)
                        with self.cond:
                            self.events.append((event, d, time.time()))
                            self.cond.notify_all()
                    event, data = "message", []
        except Exception:
            pass
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    def of(self, kind, pred=None):
        with self.cond:
            return [e for e in self.events if e[0] == kind and (pred is None or pred(e[1]))]

    def wait(self, pred, timeout=20):
        end = time.time() + timeout
        with self.cond:
            while True:
                hit = [e for e in self.events if pred(e)]
                if hit:
                    return hit[0]
                left = end - time.time()
                if left <= 0 or (self.closed and not hit):
                    raise AssertionError(f"no matching event in {timeout} s: {self.events[-5:]}")
                self.cond.wait(min(left, 0.2))

    def close(self):
        """End the stream as a closed tab would: the server sees the socket go."""
        import socket as _socket
        self.closed = True
        for sk in (self.sock, self.conn.sock):
            if sk is None:
                continue
            try:
                sk.shutdown(_socket.SHUT_RDWR)
            except OSError:
                pass
        try:
            self.resp.close()
        except Exception:
            pass
        self.conn.close()


def sse_events(base, token=TOKEN, interval=0.5):
    return SSE(base, token, interval)


def dir_md5(path):
    """md5 over every file (relative path and bytes) under path."""
    import hashlib
    h = hashlib.md5()
    for p in sorted(Path(path).rglob("*")):
        if p.is_file():
            h.update(p.relative_to(path).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def mem_ok(gb):
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024) >= gb
    except OSError:
        return False
    return False


def tmp_free_ok(gb, path="/tmp"):
    return shutil.disk_usage(path).free / 1024 ** 3 >= gb


# ---------------------------------------------------------------- a visible Firefox under Xvfb (plan T16)
XVFB_CANDIDATES = [Path(os.environ.get("MACE_GUI_XVFB", "")) if os.environ.get("MACE_GUI_XVFB") else None,
                   Path("/usr/bin/Xvfb")]


def xvfb_binary():
    for p in XVFB_CANDIDATES:
        if p and p.is_file() and os.access(p, os.X_OK):
            return p
    found = shutil.which("Xvfb")
    return Path(found) if found else None


@contextlib.contextmanager
def xvfb(display=":99", size="1920x1080x24"):
    """An Xvfb server (no root, -nolisten tcp) for a non-headless Firefox
    that renders in software; yields the display name."""
    exe = xvfb_binary()
    if exe is None or shutil.which("xdotool") is None:
        pytest.skip("needs Xvfb and xdotool: sudo pacman -S xorg-server-xvfb xdotool (or MACE_GUI_XVFB=<path to Xvfb>)")
    proc = subprocess.Popen([str(exe), display, "-screen", "0", size, "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            if subprocess.run(["xdotool", "getdisplaygeometry"], env={**os.environ, "DISPLAY": display},
                              capture_output=True).returncode == 0:
                break
            time.sleep(0.1)
        else:
            pytest.skip("Xvfb did not start")
        yield display
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def visible_firefox(display, width=1600, height=1000):
    """Firefox, not headless, on an Xvfb display, drawing WebGL with llvmpipe."""
    webdriver = pytest.importorskip("selenium.webdriver")
    from selenium.webdriver.firefox.service import Service
    env = software_gl_env()
    env.pop("MOZ_HEADLESS", None)
    env["DISPLAY"] = display
    opts = webdriver.FirefoxOptions()
    opts.add_argument(f"--width={width}")
    opts.add_argument(f"--height={height}")
    opts.set_preference("gfx.webrender.software", True)
    opts.set_preference("layers.acceleration.disabled", True)
    drv = webdriver.Firefox(options=opts, service=group_service(Service, env=env))
    return drv


def xkey(display, pid, combo):
    """A real key press through XTEST into the Firefox window of `pid`."""
    env = {**os.environ, "DISPLAY": display}
    wins = subprocess.run(["xdotool", "search", "--pid", str(pid), "--name", "Mozilla Firefox"],
                          env=env, capture_output=True, text=True).stdout.split()
    if wins:          # the browser window (not its hidden helper windows); no window manager, so focus it
        subprocess.run(["xdotool", "windowfocus", "--sync", wins[-1]], env=env, capture_output=True, timeout=5)
    subprocess.run(["xdotool", "key", combo], env=env, capture_output=True, timeout=5)
    # never leave a modifier down (--clearmodifiers would press back any it saw held)
    subprocess.run(["xdotool", "keyup", "alt", "ctrl", "shift", "super"], env=env, capture_output=True, timeout=5)


def xwindows(display, pid):
    env = {**os.environ, "DISPLAY": display}
    return len(subprocess.run(["xdotool", "search", "--pid", str(pid), "--onlyvisible", "--name", "."],
                              env=env, capture_output=True, text=True).stdout.split())
