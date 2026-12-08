"""A slab's or chain's conductivities and power factor say what they are per (U-376; ruled, round 228 item 16 (a)).

CRYSTAL divides σ, κ and the power factor of a 2D or 1D TRANSPORT run by a nominal length in each non-periodic
direction, so there they are not material properties; the Seebeck coefficient and ZT are ratios and are right. Each
such row carries the ruled note (no stored key, no value moved), and of these only a 3D material's power factor is a
Key result. On the example suite: hBN (slab), polyacetylene (chain), diamond (bulk); through the Properties tab's
route (the Calculation page's Results), ``mace database --action properties`` and the Material page.
"""
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_uxr2_i1_util import suite, suite_db, cli, st_of, calc_by_type, rows  # noqa: F401

SLAB = "per the nominal thickness CRYSTAL assumes for a slab"
CHAIN = "per the nominal cross-section CRYSTAL assumes for a chain"
NOMINAL = ("transport_power_factor_max_avg", "transport_power_factor_max_xx", "transport_power_factor_max_yy",
           "transport_power_factor_max_zz", "transport_kappa0_at_zt_max", "transport_kappa_electronic_at_zt_max",
           "transport_zt_total_kappa_electronic_at_max")
RATIOS = ("transport_seebeck_max", "transport_zt_electronic_max_avg")


def _route(root, db, cid):
    from mace.gui import properties_routes
    top = Path(root).resolve()
    st = SimpleNamespace(root=top, rel=lambda p: Path(p).resolve().relative_to(top).as_posix(),
                         resolve=lambda p: (top / p).resolve())
    return properties_routes.run_view(st, None, hint=st.rel(db), calc_id=cid)


@pytest.mark.parametrize("mid, note", [("hBN", SLAB), ("polyacetylene", CHAIN), ("diamond", None)])
def test_the_transport_rows_say_what_they_are_per(suite, mid, note):
    root, db = suite
    cid = calc_by_type(db, mid, "TRANSPORT")
    stored = {r["property_name"]: r["property_value"] for r in rows(
        db, "SELECT property_name, property_value FROM properties WHERE calc_id = ?", (cid,))}
    doc = _route(root, db, cid)
    got = {r["name"]: r for r in doc["rows"]}
    nominal = [k for k in NOMINAL if k in got]
    assert "transport_power_factor_max_avg" in nominal, sorted(got)
    for k in nominal:
        assert got[k].get("note") == note, (k, got[k].get("note"))
        assert got[k]["value"] == stored[k], k                         # no digit moves
    for k in RATIOS:
        if k in got:
            assert not got[k].get("note"), (k, got[k].get("note"))
    text = cli(root, "database", "--action", "properties", "--calc-id", cid, "--db-path", db).stdout
    line = next(x for x in text.splitlines() if x.lstrip().startswith("PF_max (average)"))
    assert (f"({note})" in line) == (note is not None), line
    j = json.loads(cli(root, "database", "--action", "properties", "--calc-id", cid, "--json", "--db-path",
                       db).stdout)
    got = {r["name"]: r for r in j["rows"]}
    assert got["transport_power_factor_max_avg"].get("note") == note


def test_only_a_bulk_power_factor_is_a_key_result(suite):
    root, db = suite
    from mace.gui import db_routes
    st = st_of(root)
    fams = {mid: {r["family"] for r in db_routes.material_doc(st, db, mid)["key_results"]["rows"] if r["primary"]}
            for mid in ("hBN", "graphene", "polyacetylene", "diamond")}
    for mid in ("hBN", "graphene", "polyacetylene"):
        assert "pf_max" not in fams[mid] and "zte_max" in fams[mid], (mid, fams[mid])
    assert {"pf_max", "zte_max"} <= fams["diamond"], fams["diamond"]
    with sqlite3.connect(str(db)) as conn:
        dims = dict(conn.execute("SELECT material_id, dimensionality FROM materials"))
    assert (dims["hBN"], dims["graphene"], dims["polyacetylene"], dims["diamond"]) == \
        ("SLAB", "SLAB", "POLYMER", "CRYSTAL")
    out = root / "pf.json"                     # the export's column keeps its stored key for hBN
    cli(root, "database", "--action", "export", "--format", "json", "--include-property",
        "transport_power_factor_max_avg", "--output", out, "--db-path", db)
    got = {r["material_id"]: r.get("transport_power_factor_max_avg") for r in json.loads(out.read_text())["data"]}
    hbn = calc_by_type(db, "hBN", "TRANSPORT")
    (want,) = rows(db, "SELECT property_value FROM properties WHERE calc_id = ? AND property_name = ?",
                   (hbn, "transport_power_factor_max_avg"))
    assert got["hBN"] == pytest.approx(want["property_value"]), got
