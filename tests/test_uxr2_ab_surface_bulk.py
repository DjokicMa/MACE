"""A slab's surface energy is taken only against the bulk it was cut from, or one named (U-390, EXT2-07; S-43).

The surface energy paired a slab with the lowest-energy 3D run of the same reduced formula and method: the suite's
graphene with diamond's reference SP (0.2812317324305304 J/m²), a different polymorph. The bulk is now the run named
with --reference bulk=, else the first 3D material up the slab's Builder records (``BuildRecord.parent``: a material
id, or a structure fingerprint the bulk's own record stores); else nothing is stored and the reason says why. Here
the record is written into the slab's materials row in the form the Builder's save writes ({"build": ...,
"build_schema": 1}); the value then equals the automatic pairing's to every digit.
"""
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

from test_value_parity_routes import CLI, REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite"
BULK = SUITE / "2-dense-3d/diamond/SPOLBP/diamond_ref_sp.out.xz"
SLAB = SUITE / "3-slab-2d/graphene/OPT/graphene_opt.out.xz"
TODAY = 0.2812317324305304
REASON = "no bulk this slab was cut from is in the database (--reference bulk=FILE|CALC_ID)"


def _cli(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "PYTHONPATH")}
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *map(str, args)], capture_output=True, text=True,
                       env=env, cwd=str(cwd), timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p


def _put(src, folder):
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / src.name[:-3]
    out.write_bytes(lzma.decompress(src.read_bytes()))
    return out


def _rows(db, name):
    with sqlite3.connect(str(db)) as conn:
        cid, mid = conn.execute("SELECT calc_id, material_id FROM calculations WHERE output_file LIKE ?",
                                ("%" + name,)).fetchone()
        rows = {n: (v, t) for n, v, t in conn.execute(
            "SELECT property_name, property_value, property_value_text FROM properties WHERE calc_id = ?", (cid,))}
    prov = json.loads(rows["extraction_provenance"][1])["derived"]["surface_energy"]
    return mid, rows, prov


def _record(db, material_id, **fields):
    from mace.core.structure import BuildRecord
    meta = {"build": BuildRecord.from_dict(fields).to_dict(), "build_schema": 1}
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE materials SET metadata_json = ? WHERE material_id = ?", (json.dumps(meta), material_id))


@pytest.fixture
def stored(tmp_path):
    bulk = _put(BULK, tmp_path / "s" / "diamond")
    slab = _put(SLAB, tmp_path / "s" / "graphene")
    db = tmp_path / "m.db"
    _cli(tmp_path, "analyze", "--extract-properties", tmp_path / "s", "--db-path", db)
    return tmp_path, db, bulk, slab


def test_a_slab_without_a_record_stores_none_and_says_why(stored):
    _, db, _, _ = stored
    _, rows, prov = _rows(db, "graphene_opt.out")
    assert prov["status"] == "skipped" and prov["reason"] == REASON
    assert not any(k.startswith("surface_energy") for k in rows)


def test_the_bulk_its_record_names(stored):
    tmp, db, _, slab = stored
    bulk_mid = _rows(db, "diamond_ref_sp.out")[0]
    slab_mid = _rows(db, "graphene_opt.out")[0]
    _record(db, slab_mid, parent=bulk_mid)
    _cli(tmp, "analyze", "--extract-properties", slab.parent, "--db-path", db)
    _, rows, prov = _rows(db, "graphene_opt.out")
    assert prov["status"] == "stored", prov
    assert rows["surface_energy_j_m2"][0] == TODAY


def test_the_bulk_its_record_names_by_fingerprint(stored):
    tmp, db, _, slab = stored
    bulk_mid = _rows(db, "diamond_ref_sp.out")[0]
    slab_mid = _rows(db, "graphene_opt.out")[0]
    _record(db, bulk_mid, provenance=[["fingerprint", "f" * 64]])
    _record(db, slab_mid, parent="f" * 64)
    _cli(tmp, "analyze", "--extract-properties", slab.parent, "--db-path", db)
    assert _rows(db, "graphene_opt.out")[1]["surface_energy_j_m2"][0] == TODAY


def test_a_named_bulk_keeps_its_value(stored):
    tmp, db, bulk, slab = stored
    _cli(tmp, "analyze", "--extract-properties", slab.parent, "--db-path", db, "--reference", f"bulk={bulk}")
    assert _rows(db, "graphene_opt.out")[1]["surface_energy_j_m2"][0] == TODAY
