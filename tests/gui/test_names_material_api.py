"""The Material page says where a material came from (PLAN-NAMES section 3.5, C2N-210).

``db/x/material``'s header gains ``inputs``: the material's recorded input (``source_file``) and every path of
``metadata_json.inputs``, each shown relative to the served folder when it lies inside it (and then opened from the
page), else as recorded. A material built from an output without a deck (the folder build's ``unknown``) has none:
the page shows no Input row for it, and its header has no ``inputs``.

The materials are recorded through ``mace_cli`` as the recording routes' own tests record them
(tests/test_names_join_routes.py: ``mace submit --track`` on the fake SLURM, the diamond run ended with its real
output; the hBN slab's deck of the same file name from another folder becomes ``NiO_projB``), and the folder build is
``mace analyze --extract-properties`` on a folder holding only an output. Then a real ``mace gui`` serves the folder.
"""
import re
import sqlite3

import pytest

import guiharness as H
import p4util as U
import test_names_join_routes as J

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"


@pytest.fixture
def recorded(tmp_path):
    J.structures()
    f = J.Folder(tmp_path, "submit")
    dia, out = J.diamond_run(f, "projA", "NiO.d12")
    f.record(dia, out)
    hbn = J.put(J.HBN / "hBN_sp.d12", f.work / "projB" / "NiO.d12")
    f.record(hbn)
    assert f.ids(dia, hbn) == {"projA/NiO.d12": "NiO", "projB/NiO.d12": "NiO_projB"}
    J.put(J.DIAMOND / "OPT" / "diamond_opt.out", f.work / "built" / "diamond_opt.out")
    r = f.mace("analyze", "--extract-properties", "built", "--db-path", "built/materials.db")
    assert r.returncode == 0 and "Traceback" not in r.text, r.text[-3000:]
    proc, base, _ = H.start_server(f.work, tmp_path / "gui-xdg", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG="none")
    try:
        yield f, base
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def _material(base, db, mid):
    st, _, doc = U.req(base, "api/db/x/material?" + "&".join([f"path={db}", f"id={mid}"]))
    assert st == 200, doc
    return doc["material"]


def test_a_recorded_material_shows_its_deck_and_a_split_one_its_own(recorded):
    f, base = recorded
    assert _material(base, "materials.db", "NiO")["inputs"] == [{"path": "projA/NiO.d12", "open": "projA/NiO.d12"}]
    assert _material(base, "materials.db", "NiO_projB")["inputs"] == [
        {"path": "projB/NiO.d12", "open": "projB/NiO.d12"}]


def test_a_material_built_from_an_output_without_a_deck_has_no_input(recorded):
    f, base = recorded
    with sqlite3.connect(str(f.work / "built" / "materials.db")) as conn:
        (mid, src), = conn.execute("SELECT material_id, source_file FROM materials").fetchall()
    assert src in ("", "unknown", None)
    assert "inputs" not in _material(base, "built/materials.db", mid)


def test_no_color_literal_in_the_material_page():
    """Colors only from css/tokens.css in the files this change touches."""
    for p in ("js/docs/db/material.js", "js/setup/panel.js"):
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", (STATIC / p).read_text()), p
