"""A nonstationary FREQ run's thermochemistry carries the sentence its plots carry (FIX2-P456a F456-196): the Key
results ZPE and Gibbs (``rows.key_results``: the Material page, the Materials view's columns) and ``mace database
--action calculations --summary`` say ``mace.workflow.status.NONSTATIONARY_NOTE``, read by the plots' one reader
(``status.plot_note``: the hand-off record beside the output, else the run's row). The values do not change.

The run is the example suite's real CRYSTAL23 diamond FREQ (``examples/suite/2-dense-3d/diamond/FREQ``), built into a
materials.db through ``mace_cli``, with the hand-off record ``mace next --freq-geometry direct`` writes beside it
(``{"flags": {"nonstationary": true}}``, the record ``test_fix_p456f_nonstationary_note`` reads from the product's own
run); the same run without the record has no note (guard)."""
import json
import lzma
import shutil
import sqlite3

import pytest

from conftest import REPO_ROOT
from mace.workflow import status
from test_value_parity_routes import cli

NOTE = status.NONSTATIONARY_NOTE
SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "FREQ"


def _build(root, flagged):
    run = root / "run"
    run.mkdir(parents=True)
    shutil.copyfile(SUITE / "diamond_freq.d12", run / "diamond_freq.d12")
    for name in ("diamond_freq.out", "diamond_freq_IRSPEC.DAT", "diamond_freq_RAMSPEC.DAT"):
        (run / name).write_bytes(lzma.decompress((SUITE / f"{name}.xz").read_bytes()))
    if flagged:
        (run / "diamond_freq.handoff").mkdir()
        (run / "diamond_freq.handoff" / "handoff.json").write_text(json.dumps({"flags": {"nonstationary": True}}))
    cli(root, "analyze", "--extract-properties", "run", "--db-path", "materials.db", "--register")
    return root / "materials.db"


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    return {k: _build(tmp_path_factory.mktemp(k), k == "flagged") for k in ("flagged", "plain")}


def _keys(db):
    from mace.properties import rows
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        mid = conn.execute("SELECT material_id FROM calculations WHERE calc_type = 'FREQ'").fetchone()[0]
        return mid, {r["family"]: r for r in rows.key_results(conn, mid)["rows"] if r["primary"]}


def test_the_key_results_carry_the_note(dbs):
    _mid, flagged = _keys(dbs["flagged"])
    _mid, plain = _keys(dbs["plain"])
    for fam in ("zpe", "gibbs"):
        assert fam in flagged and NOTE in (flagged[fam]["note"] or ""), flagged.get(fam)
        assert NOTE not in (plain[fam]["note"] or ""), plain[fam]
        assert flagged[fam]["value"] == plain[fam]["value"]                 # the value is the run's, unchanged
    assert all(NOTE not in (r["note"] or "") for f, r in flagged.items() if f not in ("zpe", "gibbs"))


@pytest.mark.parametrize("which", ["flagged", "plain"])
def test_calculations_summary_says_it(dbs, which):
    db = dbs[which]
    mid, _k = _keys(db)
    text = cli(db.parent, "database", "--action", "calculations", "--material-id", mid, "--summary", "--db-path",
               db).stdout
    lines = [ln for ln in text.splitlines() if ln.strip().startswith(("Zero-point", "ZPE", "Gibbs"))]
    assert len(lines) == 2, text
    assert all((NOTE in ln) == (which == "flagged") for ln in lines), lines


def test_the_material_page_says_it(dbs):
    from mace.gui import db_routes
    from test_fix_p3d_rows import _st
    db = dbs["flagged"]
    mid, _k = _keys(db)
    doc = db_routes.material_doc(_st(db.parent), db, mid)
    marked = {r["family"] for r in doc["key_results"]["rows"] if r["primary"] and NOTE in (r["note"] or "")}
    assert marked == {"zpe", "gibbs"}, doc["key_results"]["rows"]
