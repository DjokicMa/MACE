"""The Database explorer's server side for the Material page (UXR2-h, sitting 2), on the example suite's database
built as a user gets it (``mace examples copy`` + ``mace examples hydrate``, with the replayed QE and LAMMPS runs),
no browser:

row 16  an academic model's run: ``method_name`` (the name alone) and ``academic`` ({"date"} of its stored
        acknowledgment) beside the tagged ``method`` on the Material page's calculations, its Key results, Compare's
        heads, the Calculation payload and the Calculations list; the License filter (Any / Commercial-safe /
        Academic) of the Materials list and the Calculations list; the method filter lists the method once; ``mace
        database --action calculations`` prints the tagged method as before;
list    ``mace database --action calculations``: a run's parent and node on a second line under its row.
"""
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_uxr2_h1_api import _cli  # noqa: E402

TAG = "(academic license)"
ACK = "mace-off23-medium 2026-11-03T09:14:00Z"


def with_academic_run(src: Path, dst: Path) -> str:
    """A copy of the suite's database in which diamond has a newer single point of its SP method recorded as an
    academic model's run (its ``settings_json`` holds the license tag and the acknowledgment, as
    ``mace.builder.screen`` writes them); its calc_id. The older SP of the same method stays untagged."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    with sqlite3.connect(str(dst)) as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(calculations)")]
        got = c.execute("SELECT * FROM calculations WHERE material_id = 'diamond' AND calc_type = 'SP' AND "
                        "code = 'crystal' ORDER BY completed_at DESC LIMIT 1").fetchone()
        row = dict(zip(cols, got))
        own = json.loads(row.get("settings_json") or "{}") or {}
        own.update(license_tag=TAG, acknowledged=ACK)
        cid = "diamond_SP_academic_uxr2h"
        row.update(calc_id=cid, settings_json=json.dumps(own), completed_at="2026-11-27T12:00:00",
                   output_file=str(row.get("output_file") or "diamond_sp.out") + ".academic")
        c.execute(f"INSERT INTO calculations ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                  [row[k] for k in cols])
    return cid


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    import test_db_record as T
    root = tmp_path_factory.mktemp("uxr2_h2_api") / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    T._code_folder(root / "suite")
    _cli(root, "examples", "hydrate", "suite")
    db = root / "suite" / "materials.db"
    acad = root / "acad" / "materials.db"
    cid = with_academic_run(db, acad)
    return {"root": root, "db": db, "acad": acad, "acad_id": cid}


def _plain(suite):
    """The untagged SP of diamond's method beside the academic one."""
    from mace.properties import rows as R
    from mace.gui import db as gdb
    calcs = gdb.read(suite["acad"], lambda conn: R.calculations(conn, "diamond"))
    a = next(c for c in calcs if c["calc_id"] == suite["acad_id"])
    p = [c for c in calcs if c["calc_type"] == "SP" and c["method_name"] == a["method_name"]
         and c["calc_id"] != a["calc_id"]]
    assert p, calcs
    return a, p[-1], calcs


# --- row 16 ----------------------------------------------------------------------------------------------------------

def test_a_run_says_its_license_beside_the_tagged_method(suite):
    a, plain, calcs = _plain(suite)
    assert a["method"] == f"{a['method_name']} {TAG}" and a["academic"] == {"date": "2026-11-03"}, a
    assert plain["method"] == plain["method_name"] and plain["academic"] is None, plain
    assert all("method_name" in c and "academic" in c for c in calcs)
    assert all(c["academic"] is None for c in calcs if c["calc_id"] != a["calc_id"])


def test_key_results_compare_and_the_calculation_payload_carry_it(suite):
    from mace.gui import db as gdb
    from mace.gui import db_routes
    from mace.properties import rows as R
    from test_uxr2_i1_util import st_of
    a, plain, _c = _plain(suite)
    keys = gdb.read(suite["acad"], lambda conn: R.key_results(conn, "diamond"))["rows"]
    assert keys and all("method_name" in r and "academic" in r for r in keys), keys
    for r in keys:
        assert (r["academic"] is not None) == (r["calc_id"] == a["calc_id"]), r
    cmp = gdb.read(suite["acad"], lambda conn: R.compare(conn, [plain["calc_id"], a["calc_id"]]))
    assert [(c["method_name"], c["academic"]) for c in cmp["calcs"]] == \
        [(plain["method_name"], None), (a["method_name"], {"date": "2026-11-03"})], cmp["calcs"]
    assert cmp["calcs"][1]["method"].endswith(TAG)
    st = st_of(suite["acad"].parent)
    doc = db_routes.calc_doc(st, suite["acad"], a["calc_id"])["calc"]
    assert (doc["method"], doc["method_name"], doc["academic"]) == (a["method"], a["method_name"],
                                                                    {"date": "2026-11-03"}), doc
    assert db_routes.calc_doc(st, suite["acad"], plain["calc_id"])["calc"]["academic"] is None
    mat = db_routes.material_doc(st, suite["acad"], "diamond")
    assert {c["calc_id"]: c["academic"] for c in mat["calculations"]}[a["calc_id"]] == {"date": "2026-11-03"}


def test_the_license_filter_and_the_method_listed_once(suite):
    from mace.gui import db as gdb
    a, plain, _c = _plain(suite)
    rows = gdb.calculations_page(suite["acad"], limit=200)["rows"]
    got = {r["calc_id"]: r for r in rows}
    assert (got[a["calc_id"]]["method_name"], got[a["calc_id"]]["academic"]) == (a["method_name"],
                                                                                  {"date": "2026-11-03"})
    assert got[a["calc_id"]]["method"] == a["method"] and got[plain["calc_id"]]["academic"] is None
    acad = gdb.calculations_page(suite["acad"], gdb.Filters(license="academic"), limit=200)["rows"]
    assert [r["calc_id"] for r in acad] == [a["calc_id"]], acad
    safe = {r["calc_id"] for r in gdb.calculations_page(suite["acad"], gdb.Filters(license="commercial"),
                                                         limit=200)["rows"]}
    assert a["calc_id"] not in safe and plain["calc_id"] in safe and len(safe) == len(rows) - 1
    # the Materials list: Academic is diamond alone; Commercial-safe every material without such a run
    mats = {r["material_id"] for r in gdb.page(suite["acad"], limit=200)["rows"]}
    acad_m = {r["material_id"] for r in gdb.page(suite["acad"], filters=gdb.Filters(license="academic"),
                                                limit=200)["rows"]}
    safe_m = {r["material_id"] for r in gdb.page(suite["acad"], filters=gdb.Filters(license="commercial"),
                                                limit=200)["rows"]}
    assert acad_m == {"diamond"} and safe_m == mats - {"diamond"}, (acad_m, safe_m)
    assert gdb.Filters(license="other").license == ""
    assert "license: Academic" in gdb.Filters(license="academic").describe()
    # the method filter lists the method once, by its name
    methods = gdb.stats(suite["acad"])["methods"]
    assert methods.count(a["method_name"]) == 1 and a["method"] not in methods, methods


def test_the_cli_prints_the_tagged_method_as_before(suite):
    a, plain, _c = _plain(suite)
    out = _cli(suite["acad"].parent, "database", "--action", "calculations", "--material-id", "diamond",
               "--db-path", "materials.db").stdout
    line = next(x for x in out.splitlines() if a["calc_id"] in x)
    assert line.rstrip().endswith(a["method"]) and TAG in line, line
    line = next(x for x in out.splitlines() if plain["calc_id"] in x and "<-" not in x)
    assert TAG not in line, line


# --- the listing's width ---------------------------------------------------------------------------------------------

def test_a_run_s_parent_and_node_go_under_its_row(suite):
    from mace.gui import db as gdb
    from mace.properties import rows as R
    out = _cli(suite["db"].parent, "database", "--action", "calculations", "--material-id", "diamond",
               "--db-path", "materials.db").stdout
    calcs = gdb.read(suite["db"], lambda conn: R.calculations(conn, "diamond"))
    lines = out.splitlines()
    for c in calcs:
        i = next(j for j, x in enumerate(lines) if c["calc_id"] in x and not x.startswith(" "))
        assert "<-" not in lines[i], lines[i]
        if c["parent"]:
            under = lines[i + 1]
            assert under.startswith("    <- " + c["parent"]), (lines[i], under)
            assert under.endswith(" (inferred)") == (c["edge"] == "inferred"), under
    # each listing line is shorter than the longest of the base's form (type, id, status, date, method, parent)
    base = max(len("  ".join(x for x in (c["type_label"], c["calc_id"], c["status"], (c["completed_at"] or "")[:16],
                                         c["method"] or "", f"<- {c['parent']}" if c["parent"] else "") if x))
               for c in calcs)
    assert max(len(x) for x in lines) < base, (base, lines)
