"""A property filter, the export's values and the analysis readers read only the rows of the names they use
(FIX-P456d WO-2, DBV-SPEC §12.1): a filter in the Materials view no longer reads the whole ``properties`` table into
the server's memory.

Independent source (V2): a database of 2,000 materials written here with real row shapes (an OPT, SP, plain FREQ,
phonon-DOS FREQ, BAND and DOSS run each, 40 stored keys per SCF run), so the row count of each name is known by
construction; a tracing connection counts the rows each route fetches from ``properties``.
"""
import random
import re
import sqlite3
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
N_MATERIALS = 2000
NOISE = [f"noise_key_{k:02d}" for k in range(36)]
#: the readers WO-1 hands to mace.properties.select: none of them reads every property row
#: the keys the rule reads beside the names asked (the cell of each run: mace.properties.select.CELL_KEYS)
CELL = ("atoms_in_unit_cell", "electronic_energy_au", "total_energy_corrected_au")
READERS = ["mace/gui/db.py", "mace/utils/db_export_values.py", "mace/database/query/filters.py",
           "mace/database/analysis/comparison.py", "mace/database/analysis/correlation.py",
           "mace/database/analysis/aggregation.py", "mace/database/analysis/distribution.py"]


def make(path):
    from mace.database.materials import MaterialDatabase
    MaterialDatabase(str(path), ase_db_path=str(Path(path).parent / "structures.db"))
    rnd = random.Random(7)
    conn = sqlite3.connect(str(path))
    method = '{"name": "PBE", "method_class": "dft"}'
    mats, calcs, props = [], [], []
    for m in range(N_MATERIALS):
        mid = f"m{m:05d}"
        mats.append((mid, "C2", "CRYSTAL", "2026-01-01", "2026-01-01"))
        for k, (t, sub, atoms) in enumerate((("OPT", None, 2), ("SP", None, 2), ("FREQ", None, 2),
                                             ("FREQ", "PHONON_DOS", 16), ("BAND", None, None),
                                             ("DOSS", None, None))):
            cid = f"{mid}_{k}"
            calcs.append((cid, mid, t, sub, "completed", "2026-01-01", f"2026-01-0{k + 1}T00:00:00", "crystal",
                          method, f"{mid}_1" if t in ("BAND", "DOSS") else None))
            vals = {}
            if atoms:
                vals.update({"atoms_in_unit_cell": atoms, "density": rnd.uniform(1, 6),
                             **{n: rnd.random() for n in NOISE}})
            if t == "FREQ":
                vals.update({"zero_point_energy_ev": rnd.random(), "electronic_energy_au": -76.2,
                             "total_energy_corrected_au": -76.2 * (8 if sub else 1)})
            if t in ("BAND",):
                vals["band_fundamental_gap_ev"] = rnd.uniform(0, 8)
            for n, v in vals.items():
                props.append((mid, cid, "x", n, v, "2026-01-01"))
    conn.executemany("INSERT INTO materials (material_id, formula, dimensionality, created_at, updated_at) "
                     "VALUES (?, ?, ?, ?, ?)", mats)
    conn.executemany("INSERT INTO calculations (calc_id, material_id, calc_type, calc_subtype, status, created_at, "
                     "completed_at, code, method_json, prerequisite_calc_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     calcs)
    conn.executemany("INSERT INTO properties (material_id, calc_id, property_category, property_name, "
                     "property_value, extracted_at) VALUES (?, ?, ?, ?, ?, ?)", props)
    conn.commit()
    conn.close()
    return path


class Tracing:
    """A connection that counts the rows fetched by each statement that reads the ``properties`` table."""

    def __init__(self, conn):
        self._conn = conn
        self.reads = []                 # (sql, rows)

    def execute(self, sql, *args):
        cur = self._conn.execute(sql, *args)
        if re.search(r"\bFROM\s+properties\b", sql):
            got = cur.fetchall()
            self.reads.append((sql, len(got)))
            return _Rows(got, cur.description)
        return cur

    def __getattr__(self, name):
        return getattr(self._conn, name)


class _Rows(list):
    def __init__(self, rows, description):
        super().__init__(rows)
        self.description = description

    def fetchall(self):
        return list(self)

    def fetchone(self):
        return self[0] if self else None


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    return make(tmp_path_factory.mktemp("big") / "materials.db")


def _count(db, names):
    with sqlite3.connect(str(db)) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM properties WHERE property_name IN ({','.join('?' * len(names))})",
                            names).fetchone()[0]


@pytest.mark.parametrize("expr, names", [("density > 3.5", ["density"]),
                                         ("gap > 5", ["band_fundamental_gap_ev", "band_gap"]),
                                         ("zpe < 0.5", ["zero_point_energy_ev"])])
def test_a_filter_reads_the_rows_of_its_name_only(big, expr, names):
    from mace.gui import db as gui_db
    allowed = _count(big, names + list(CELL))
    total = _count(big, NOISE + names + list(CELL))
    with sqlite3.connect(str(big)) as raw:
        raw.row_factory = sqlite3.Row
        conn = Tracing(raw)
        got = gui_db.filter_ids(conn, [expr])
    assert got, expr
    read = sum(n for _sql, n in conn.reads)
    assert all("property_name IN" in sql for sql, _n in conn.reads), conn.reads
    assert read <= allowed < total / 4, (read, allowed, total)


def test_the_export_values_read_the_named_keys_only(big):
    from mace.utils import db_export_values
    with sqlite3.connect(str(big)) as raw:
        conn = Tracing(raw)
        got = db_export_values.property_values(conn, [f"m{k:05d}" for k in range(N_MATERIALS)], ["density"])
    assert len(got) == N_MATERIALS
    assert sum(n for _sql, n in conn.reads) <= _count(big, ["density", *CELL])


def test_no_reader_reads_every_property_row():
    """The readers of a material's value leave the choice to mace.properties.select: none of them runs
    ``SELECT * FROM properties`` or calls ``get_all_properties`` (kept for ``export --properties-only``)."""
    bad = []
    for rel in READERS:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for pat in (r"SELECT \* FROM properties", r"get_all_properties\(", r"get_material_properties\("):
            if re.search(pat, text):
                bad.append((rel, pat))
    src = (REPO_ROOT / "mace/database/materials.py").read_text(encoding="utf-8")
    for fn in ("filter_materials_by_properties", "filter_materials_advanced"):
        body = src[src.index(f"def {fn}("):]
        body = body[:body.index("\n    def ", 10)]
        if "get_all_properties" in body:
            bad.append(("materials.py", fn))
    assert bad == []
