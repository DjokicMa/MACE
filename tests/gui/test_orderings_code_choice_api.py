"""The Material page's "Continue With…" for a material run in more than one code (a server and HTTP, no browser):
the page's payload offers the codes first (``orderings.codes``: ``mace.properties.rows.code_choices``, each code's
choices those ``select_orderings`` gives with that code), with nothing ticked until one is chosen; the route
``POST db/x/orderings/copy`` with ``code`` writes what ``mace database --action orderings --select lowest --code``
writes; without ``code`` nothing is written and the answer is the line naming the choice; a code MACE does not know
is refused with its sentence. On the example suite's four magnetic studies (CRYSTAL and Quantum ESPRESSO), built
as tests/test_mag_h_rows.py builds them; a material of one code has no ``codes``.
"""
import filecmp
import json
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
import test_mag_h_rows as R  # noqa: E402

DB = "real/materials.db"
QDB = "qe/materials.db"
QE = ("qe/2-dense-3d/NiO/MAGNETIC", "qe/3-slab-2d/CrI3/MAGNETIC")


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("orderings_code_api")
    root = tmp / "root"
    root.mkdir()
    R.build(R._copy_studies(root / "real"), tmp)
    R.build(R._copy_studies(root / "qe", QE), tmp)
    proc, base, _ = H.start_server(root, tmp / "gui-xdg", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG="none")
    try:
        yield root, base, tmp
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def _rows(root, db, mid):
    from mace.gui import db as gdb
    from mace.properties import rows
    return gdb.read(root / db, lambda conn: rows.orderings(conn, mid))


def _tree(p: Path):
    return sorted(x.relative_to(p).as_posix() for x in p.rglob("*") if x.is_file())


def test_the_payload_offers_the_codes_first(served):
    from mace.properties import rows
    root, base, _ = served
    st, _, doc = U.req(base, f"api/db/x/material?path={DB}&id=CrI3")
    assert st == 200, doc
    o = _rows(root, DB, "CrI3")
    norm = lambda x: json.loads(json.dumps(x))          # noqa: E731
    assert [(c["code"], c["name"]) for c in doc["orderings"]["codes"]] == [("crystal", "CRYSTAL"),
                                                                          ("qe", "Quantum ESPRESSO")]
    for c in doc["orderings"]["codes"]:
        want = rows.select_orderings(o, "all", code=c["code"])
        assert c["choices"] == norm(want) and want["selected"], c
        assert c["choices"]["group"] == next(g["caption"] for g in o["groups"] if g["code"] == c["code"])
    # without a code: nothing to tick, the line naming the choice
    assert doc["orderings"]["choices"]["selected"] == []
    assert doc["orderings"]["choices"]["lines"][-1].endswith("give --code crystal or --code qe to select from one "
                                                             "code's table")
    # one code: no choice of code
    st, _, one = U.req(base, f"api/db/x/material?path={QDB}&id=CrI3")
    assert st == 200 and "codes" not in one["orderings"] and one["orderings"]["choices"]["selected"], one["orderings"]


@pytest.mark.parametrize("code", ["crystal", "qe"])
def test_the_route_with_a_code_writes_what_the_command_writes(served, code):
    root, base, tmp = served
    o = _rows(root, DB, "NiO")
    low = next(g for g in o["groups"] if g["code"] == code)["rows"][0]["ordering"]
    st, _, got = U.req(base, "api/db/x/orderings/copy", data={"path": DB, "id": "NiO", "dest": f"route-{code}",
                                                              "chosen": [low], "code": code})
    assert st == 200, got
    cli = subprocess.run([sys.executable, str(R.MACE_CLI), "--no-banner", "database", "--action", "orderings",
                          "--material-id", "NiO", "--db-path", str(root / DB), "--select", "lowest", "--code", code,
                          "--copy-to", str(root / f"cli-{code}")], cwd=str(tmp), env=R._env(tmp),
                         capture_output=True, text=True, timeout=600)
    assert cli.returncode == 0, cli.stdout + cli.stderr
    a, b = root / f"route-{code}", root / f"cli-{code}"
    assert _tree(a) == _tree(b) == ["NiO.mcif", "README.txt", "magnetic_ordering.json"]
    for f in ("NiO.mcif", "magnetic_ordering.json"):
        assert filecmp.cmp(a / f, b / f, shallow=False), f
    caption = next(g["caption"] for g in o["groups"] if g["code"] == code)
    assert f"NiO: ranked within {caption} (--code {code}); the runs of other codes are not ranked against it" \
        in got["lines"]


def test_without_a_code_nothing_is_written(served):
    root, base, _ = served
    st, _, got = U.req(base, "api/db/x/orderings/copy", data={"path": DB, "id": "CrI3", "dest": "nocode",
                                                              "chosen": ["FM"]})
    assert st == 200, got
    assert not (root / "nocode").exists() and got["written"] == {}
    assert got["lines"][-2].endswith("give --code crystal or --code qe to select from one code's table"), got
    assert got["lines"][-1] == "Nothing was selected, so nothing was copied."


def test_a_code_it_does_not_know_is_refused(served):
    root, base, _ = served
    st, _, got = U.req(base, "api/db/x/orderings/copy", data={"path": DB, "id": "CrI3", "dest": "unknown",
                                                              "rule": "lowest", "code": "vasp"})
    assert st == 400 and "--code vasp: not a code MACE knows" in str(got), (st, got)
    assert not (root / "unknown").exists()
