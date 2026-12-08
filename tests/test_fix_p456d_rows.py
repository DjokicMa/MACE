"""Two small rows of FIX-P456d: the COOP run's interaction count reads as words (F456-102), and the primary method's
levels have one source beside the method tiers (F456-136).

Independent sources (V2): the label is the form CRY-PROP-b gave its own counts ("Reflections computed",
``mace/properties/display.py``); the COOP run's count is its ``.d3``'s interactions, stored by the suite's build
(``2-dense-3d/diamond/COOP``); the levels are the values at ``a2c6d9309`` (``mace/properties/rows.py:597``), held
here by hand so no level changes.
"""
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"


def test_the_coop_count_label_has_words():
    from mace.properties import display
    assert display.describe("coop_num_interactions")["label"] == "Interactions computed"


def test_the_properties_action_and_tab_show_the_words(suite_db):  # noqa: F811
    with sqlite3.connect(str(suite_db)) as conn:
        cid = conn.execute("SELECT calc_id FROM properties WHERE property_name = 'coop_num_interactions' "
                           "ORDER BY calc_id LIMIT 1").fetchone()[0]
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(HOME=str(suite_db.parent), MACE_FOLDER_SETTINGS="none")
    run = lambda *a: subprocess.run([sys.executable, str(CLI), "--no-banner", "database", "--db-path", str(suite_db),
                                     "--action", "properties", "--calc-id", cid, *a], capture_output=True, text=True,
                                    env=e, cwd=str(suite_db.parent), timeout=300)
    p = run()
    assert p.returncode == 0 and "Interactions computed" in p.stdout, p.stdout[-3000:] + p.stderr[-2000:]
    assert "Coop num interactions" not in p.stdout
    doc = json.loads(run("--json").stdout)          # the GUI's Properties tab rows (the same document)
    rows = doc["rows"] if isinstance(doc, dict) else doc
    labels = {r["name"]: r["label"] for r in rows if isinstance(r, dict) and "name" in r}
    assert labels.get("coop_num_interactions") == "Interactions computed", labels


def test_the_primary_method_levels_have_one_source():
    from mace.core import methods
    from mace.properties import rows
    assert rows.METHOD_LEVELS is methods.PRIMARY_LEVELS
    assert set(methods.PRIMARY_LEVELS) == set(methods.METHOD_CLASSES)
    assert dict(rows.METHOD_LEVELS) == {"semiempirical": 2, "dft": 2, "hf": 2, "post-hf": 2, "forcefield": 1,
                                        "mlip": 1}
