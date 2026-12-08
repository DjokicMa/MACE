"""FIX-W13a: carried W12 items.

- `mace site`, the GUI's site view (Settings > Advanced: cluster defaults) and the Submit dialog's Site row
  show [crystal] node_features, the setting that writes a --constraint into every CRYSTAL job script, with
  the same text in the CLI and the GUI. The value here is this test's own (MACE ships none).
- The three connect askers (mace gui connect, scripts/mace-gui-connect.sh and .ps1) ask in one order:
  Gateway, the dev-node hint, Node, then Jump host.
- The properties table names both temperatures the carrier concentrations are stored at.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))

MACE_CLI = REPO_ROOT / "mace_cli"
FEATURES = "milan|genoa"          # a test-local value, never a shipped one
NODE_LINE = "  Node types:  "


def _site_toml(tmp):
    path = tmp / "cfg" / "site.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'[crystal]\nnode_features = "{FEATURES}"\n')
    return path


def _node_lines(text):
    return [ln for ln in text.splitlines() if ln.startswith(NODE_LINE)]


# ------------------------------------------------------------------ node_features: CLI, site view, Submit dialog
@pytest.fixture(scope="module")
def served(tmp_path_factory):
    import submit_util as SU
    tmp = tmp_path_factory.mktemp("fix_w13a_site")
    path = _site_toml(tmp)
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(path))
    s.site = path
    yield s
    s.stop()


def _twin(s, *args):
    """`mace site ...` typed in a shell with the server's environment."""
    import submit_util as SU
    env = {k: v for k, v in os.environ.items() if k not in ("MACE_HOME", "PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}
    env.update(s.env)
    return subprocess.run([sys.executable, str(SU.MACE_CLI), "--no-banner", "site", *args], cwd=str(s.root), env=env,
                          capture_output=True, text=True, timeout=300)


def test_site_view_shows_node_features_as_mace_site_does(served):
    st, _, r = served.req("api/site/settings")
    assert st == 200, r
    gui = _node_lines(r["text"])
    cli = _node_lines(_twin(served).stdout)
    assert gui == cli and len(gui) == 1, (gui, cli)
    assert gui[0].startswith(f"{NODE_LINE}{FEATURES}  ([crystal] node_features, CRYSTAL jobs)  (")
    assert gui[0].endswith(f": {served.site})"), gui


def test_submit_dialogs_site_data_carries_node_features(served):
    st, _, caps = served.req("api/submit/capabilities")
    assert st == 200, caps
    d = json.loads(_twin(served, "--json").stdout)
    assert caps["site"]["node_features"] == d["node_features"]
    assert d["node_features"]["value"] == FEATURES


def test_submit_dialog_lists_node_types_beside_constraint():
    """The Site row's own text, in the dialog's script: a Node types row right after the Constraint row."""
    js = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "submit_dialog.js").read_text(encoding="utf-8")
    con = js.index('rows.push(["Constraint"')
    node = js.index('rows.push(["Node types"')
    assert con < node < js.index('rows.push(["Extra"')
    assert "[crystal] node_features, CRYSTAL jobs" in js[node:node + 400]


@pytest.mark.gui
def test_submit_dialog_shows_node_types_in_the_browser(tmp_path):
    pytest.importorskip("selenium.webdriver")
    pytest.importorskip("ase")
    import guiharness as H
    import p4util as U
    import submit_util as SU
    from test_submit_batch_e2e import _click_item, _decks, _dialog, _menu_rows, _right_click
    root = H.examples_copy(tmp_path)
    _decks(root)
    fake = SU.FakeSlurm(tmp_path / "fs", {"sacct": {}})
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    env["MACE_SITE_CONFIG"] = str(_site_toml(tmp_path))
    app = U.start_app(tmp_path, root=root, **env)
    try:
        drv = app[0]
        _right_click(drv, '#file-list .file[data-path="proj/decks/mat1_sp.d12"]', app[1])
        _menu_rows(drv, "Explorer menu")
        _click_item(drv, "Submit…")
        _dialog(drv)
        H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=site-details]')", 15)
        shown = drv.execute_script("""return [...document.querySelectorAll('#submit-dialog [data-part=site-details] > dt')]
            .map((d) => [d.dataset.site, d.nextElementSibling.textContent.replace(/\\s+/g, ' ').trim()])""")
        keys = [k for k, _ in shown]
        assert "node-types" in keys and keys.index("node-types") == keys.index("constraint") + 1, shown
        text = dict(shown)["node-types"]
        assert text.startswith(f"{FEATURES} ([crystal] node_features, CRYSTAL jobs)"), text
        U.no_errors(drv)
    finally:
        U.stop_app(app)


# ------------------------------------------------------------------ the connect askers' question order
ORDER = ["Gateway (your cluster's login host", "Login nodes are shared; prefer a dev node for MACE GUI.",
         "Node to run on (blank = the gateway itself): ",
         "Jump host before the gateway (blank = none; most clusters need none): ",
         "Folder to open there (blank = your home folder): "]


def test_mace_gui_connect_asks_node_before_jump_host():
    from mace.gui import connect as C
    seen = []
    answers = iter(["me@gw.example.edu", "dev-node-01", "", "", "", "", ""])

    def ask(q):
        seen.append(q)
        return next(answers)
    prof = C.first_run_prompts(ask, say=seen.append)
    at = 0
    for s in ORDER:
        at = next(i for i in range(at, len(seen)) if seen[i].startswith(s)) + 1      # each one, in this order
    assert prof == {"gateway": "me@gw.example.edu", "node": "dev-node-01", "_name": "default"}


@pytest.mark.parametrize("script", ["mace-gui-connect.sh", "mace-gui-connect.ps1"])
def test_connect_scripts_ask_node_before_jump_host(script):
    text = (REPO_ROOT / "scripts" / script).read_text(encoding="utf-8")
    at = [text.index(s) for s in ORDER]
    assert at == sorted(at), dict(zip(ORDER, at))
    assert all(text.count(s) == 1 for s in ORDER[1:])


# ------------------------------------------------------------------ "at 298.15 K and 300 K"
# The two temperatures: 298.15 K is 25 °C (25 + 273.15, hand calculation), the _298k keys of round 20; 300 K the
# _300k keys, which keep their true 300 K values (MARCUS_RULINGS.md round 20).
def test_properties_table_names_both_temperatures():
    from mace.properties import inventory
    rows = [r for r in inventory.markdown().splitlines() if "Carrier concentrations against the Fermi level" in r]
    assert len(rows) == 1 and "at 298.15 K and 300 K;" in rows[0] and "at 300 K;" not in rows[0], rows
    doc = (REPO_ROOT / "docs" / "properties.md").read_text(encoding="utf-8")
    assert rows[0] in doc
    prose = " ".join(doc.split())
    assert "carrier concentrations against the Fermi level at 298.15 K and 300 K with the" in prose
    assert "Fermi level at 300 K" not in prose
