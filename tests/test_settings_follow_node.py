"""The right editor group takes its window's settings when it merges the server's copy (FIX-M10b (a)).

The right group is a same-origin page (``./?pane=side``) with its own instance of settings.js over the
window's localStorage. The window saves a change 500 ms after it is made and drops the key from the
shared pending list when the save returns. When that save returns after the group's ``api("boot")``
and before its merge, the group's merge sees the server's older copy and no pending key: without
``follow`` it takes the older value (the race the e2e theme test hit under load); with ``follow``
(the window's values, read at the merge) it takes the window's.

Two module instances of settings.js (one URL each) over one stub localStorage reproduce it in node,
with no browser and no timing: the save is held, then released, by hand.
"""
import json
import shutil
import subprocess

import pytest

from conftest import REPO_ROOT

SETTINGS_JS = REPO_ROOT / "mace" / "gui" / "static" / "js" / "settings.js"

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")

SCRIPT = r"""
const mode = process.argv[2];
const stub = () => { const m = new Map(); return { getItem: (k) => (m.has(k) ? m.get(k) : null),
  setItem: (k, v) => { m.set(k, String(v)); }, removeItem: (k) => { m.delete(k); } }; };
globalThis.localStorage = stub();             // one origin: the window and its right group share it
globalThis.sessionStorage = stub();
globalThis.addEventListener = () => {};
globalThis.document = { addEventListener: () => {}, visibilityState: "visible" };
const url = process.argv[3];
const win = await import(url + "?window");
const pane = await import(url + "?pane");

// the server's gui.json: nothing set yet (theme is its default)
const server = {};
let release;
const held = new Promise((r) => { release = r; });
win.init(async (path, opts) => {
  if (path === "profile") {
    await held;                                // the save is on its way
    const s = opts.body.settings;
    Object.assign(server, s.set);
    for (const k of s.unset) delete server[k];
    return { path: "/home/u/.config/mace/gui.json", settings: { ...server }, rejected: {} };
  }
  return { settings: { ...server }, path: "/home/u/.config/mace/gui.json" };
});
await win.syncFromServer({ settings: {}, path: "/home/u/.config/mace/gui.json" });
win.set("theme", "dark");                      // pending: ["theme"], localStorage: dark
const saving = win.flush();                    // the window's save starts (held)

// the right group starts: its boot answer is the server's copy before the save lands
pane.init(async () => { throw new Error("the group's own saves are not under test"); });
const boot = { settings: { ...server }, path: "/home/u/.config/mace/gui.json" };
release();
await saving;                                  // the save returned: the pending list is empty
const pendingAtMerge = JSON.parse(localStorage.getItem("mace.gui.settings.pending") || "[]");
await pane.syncFromServer(boot, mode === "follow" ? { follow: () => win.nonDefault() } : undefined);
console.log(JSON.stringify({ pane: pane.get("theme"), window: win.get("theme"), server: server.theme || null,
  pendingAtMerge, stored: JSON.parse(localStorage.getItem("mace.gui.settings.v1")).theme }));
process.exit(0);
"""


def _run(tmp_path, mode):
    script = tmp_path / "follow.mjs"
    script.write_text(SCRIPT)
    r = subprocess.run(["node", str(script), mode, SETTINGS_JS.as_uri()], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_without_follow_the_group_takes_the_servers_older_copy(tmp_path):
    got = _run(tmp_path, "plain")
    # the race itself: the save had landed (nothing pending), but the group's boot copy predates it
    assert got["pendingAtMerge"] == [] and got["server"] == "dark" and got["window"] == "dark", got
    assert got["pane"] == "system", got


def test_with_follow_the_group_takes_the_windows_values(tmp_path):
    got = _run(tmp_path, "follow")
    assert got["pendingAtMerge"] == [] and got["window"] == "dark", got
    assert got["pane"] == "dark", got
    # the group saves nothing: the shared copy is the window's
    assert got["stored"] == "dark", got
