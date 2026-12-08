"""Batch Setup takes the rejoin setting the page sends from Settings › Calculation defaults, as the code pane does
(the rejoin setting on every route: decision 58).

The batch page sends ``codeDefaults()`` (``setup/code_switch.js``: the Settings method and ``rejoin`` /
``rejoin_margin``) with ``batch/plan``; the representative's options file then holds the value, and each file is
written as ``mace convert --code qe`` writes it with ``--rejoin off``: for ``water_neg.cif`` the file's own positions,
M_P3's recorded ``tests/data/whole/base/water_neg.pwi`` (tests/test_rejoin_routes.py gives the hand values)."""
import json
import shutil

import pytest

import submit_util as SU
import guiharness as H

pytest.importorskip("ase")

WHOLE = H.REPO_ROOT / "tests" / "data" / "whole"


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("batch_rejoin")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    site = tmp / "site.toml"
    site.write_text("", encoding="utf-8")
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo), MACE_FOLDER_SETTINGS="none")
    (s.root / "cifs").mkdir()
    shutil.copyfile(WHOLE / "water_neg.cif", s.root / "cifs" / "water_neg.cif")
    try:
        yield s
    finally:
        s.stop()
        import os
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _api(s, route, body, timeout=900):
    r = s.req(route, {**body, "wait": 1})
    if r[0] in (400, 403, 404, 409):
        return r[0], r[2]
    return s.task_result(r, timeout=timeout)


def test_settings_rejoin_reaches_every_file_of_the_batch(srv):
    body = {"folder": "cifs", "files": ["cifs/water_neg.cif"], "calc": "SP", "code": "qe", "selection": {},
            "values": {}, "representative": "cifs/water_neg.cif", "qe_functional": "", "lammps_force_field": "",
            "rejoin": "off", "rejoin_margin": ""}
    st, plan = _api(srv, "api/batch/plan", body)
    assert st == 200, plan
    assert json.loads(plan["template"])["values"].get("rejoin") == "off", plan["template"]
    (f,) = plan["files"]
    assert f["status"] == "ok", f
    deck = srv.req(f"api/batch/deck?batch_id={plan['batch_id']}&rel=cifs/water_neg.cif")[2]
    assert deck["deck"] == (WHOLE / "base" / "water_neg.pwi").read_text(encoding="utf-8")
