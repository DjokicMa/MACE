"""FR-D-1 server side, without a browser: Search in under Custom (MAG-SPEC §4.1's table: This cell and A supercell
only).

Calculation Setup with Custom and a searched cell ("Cells up to 2×") gets one refusal line from the CLI, not a
traceback; under Custom the searched cells of Search in are grayed with their reason (CRYSTAL's pane and Quantum
ESPRESSO's form), and the order's row tells the form to drop a searched cell when Custom is chosen; the list's route
answers the same pair with the reason.
"""
import pytest

import guiharness as H
import submit_util as SU

pytestmark = H.needs_ase
pytest.importorskip("spglib")

from mace.magnetic import cli, texts  # noqa: E402
from test_mag_e_custom_api import NIO_CIF  # noqa: E402
from test_mag_e_form_api import _run, nio  # noqa: E402,F401

GRAYED = texts.CUSTOM_CELL


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("f14a_custom_cell")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    (s.root / "NiO.cif").write_text(NIO_CIF)
    try:
        yield s
    finally:
        s.stop()


def _cell(fields):
    f = next(x for x in fields if x["key"] == "magnetic.cell")
    return {c["value"]: (c.get("offered"), c.get("reason")) for c in f["choices"]}


def test_custom_on_a_searched_cell_is_one_refusal_line(nio, tmp_path):  # noqa: F811
    r = _run(nio, tmp_path / "w", {"magnetic.order": "custom", "magnetic.cell": "2x"}, calc="SP")
    assert not r.get("deck"), sorted(r)
    log = r.get("log") or ""
    assert "Traceback" not in log and "ValueError" not in log, log[-2000:]
    assert cli.CUSTOM_CELL.format(n="2") in (r.get("refused") or ""), r.get("refused")


def test_custom_grays_the_searched_cells_with_their_reason(nio, tmp_path):  # noqa: F811
    r = _run(nio, tmp_path / "w", {"magnetic.order": "custom"}, calc="SP")
    assert r.get("deck"), r.get("refused")
    cells = _cell(r["optionform"]["fields"])
    assert cells["2x"] == (False, GRAYED) and cells["4x"] == (False, GRAYED), cells
    assert cells["this"][0] is True and cells["supercell"][0] is True, cells
    order = next(x for x in r["optionform"]["fields"] if x["key"] == "magnetic.order")
    assert order["clears"] == {"value": "custom", "key": "magnetic.cell", "values": ["2x", "4x"]}


def test_antiferromagnetic_offers_every_cell(nio, tmp_path):  # noqa: F811
    r = _run(nio, tmp_path / "w", {"magnetic.order": "antiferromagnetic"}, calc="SP")
    assert all(v[0] is True for v in _cell(r["optionform"]["fields"]).values())


def test_quantum_espresso_s_form_grays_them_too(srv):
    body = {"selection": {"code": "qe", "calc_type": "SP"}, "path": "NiO.cif"}
    st, _, f = srv.req("api/setup/form", dict(body, values={"magnetic.order": "custom"}))
    assert st == 200, f
    cells = _cell(f["fields"])
    assert cells["2x"] == (False, GRAYED) and cells["4x"] == (False, GRAYED), cells
    st, _, f = srv.req("api/setup/form", dict(body, values={"magnetic.order": "ferrimagnetic"}))
    assert st == 200, f
    assert all(v[0] is True for v in _cell(f["fields"]).values())


def test_the_list_s_route_answers_the_pair_with_the_reason(srv):
    st, _, r = srv.req("api/setup/magnetic", {"path": "NiO.cif", "code": "crystal", "order": "custom", "cell": "2x",
                                              "moments": {"Ni": 2}})
    assert st == 400 and GRAYED in str(r), (st, r)
