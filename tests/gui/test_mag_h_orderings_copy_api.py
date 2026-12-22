"""The Magnetic orderings card's "Continue With…" route, ``POST db/x/orderings/copy`` (a server and HTTP, no
browser): the copy is ``mace.magnetic.select.copy``, the one ``mace database --action orderings --select`` calls, so
the route and the command write the same files and say the same lines (on the example suite's Quantum ESPRESSO NiO
study, built as tests/test_mag_h_rows.py builds it). Refused, with a sentence and nothing written: a destination
outside the served folder or hidden, a destination that exists and is not empty, a file that is not a MACE database.
A run the rule leaves out comes back as its line in the answer.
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
from test_mag_h_select import QE, _moments  # noqa: E402

DB = "qe/materials.db"
XDB = "x/materials.db"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from mace.core.units import RY_TO_EV
    tmp = tmp_path_factory.mktemp("magh_api")
    root = tmp / "root"
    root.mkdir()
    R.build(R._copy_studies(root / "qe", QE), tmp)
    x = R._copy_studies(root / "x", QE)
    _moments(x / R.QE_NIO, "AFM-1", "AFM-1-x", [-0.3, -0.3, 1.48, 1.48], "2.36",
             2 * (R._ry_per_fu(x, "AFM-2", 2) - 0.050 / RY_TO_EV))
    R.build(x, tmp)
    (root / "notadb").mkdir()
    (root / "notadb" / "materials.db").write_bytes(b"not a database")
    proc, base, _ = H.start_server(root, tmp / "gui-xdg", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG="none")
    try:
        yield root, base, tmp
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def _copy(base, **body):
    return U.req(base, "api/db/x/orderings/copy", data=body)


def _tree(p: Path):
    return sorted(x.relative_to(p).as_posix() for x in p.rglob("*") if x.is_file())


def test_the_route_and_the_command_write_the_same(served):
    root, base, tmp = served
    st, _, got = _copy(base, path=DB, id="NiO", dest="sel-route", rule="lowest", sequence="OPT,SP")
    assert st == 200, got
    cli = subprocess.run([sys.executable, str(R.MACE_CLI), "--no-banner", "database", "--action", "orderings",
                          "--material-id", "NiO", "--db-path", str(root / DB), "--select", "lowest", "--copy-to",
                          str(root / "sel-cli"), "--sequence", "OPT,SP"], cwd=str(tmp), env=R._env(tmp),
                         capture_output=True, text=True, timeout=600)
    assert cli.returncode == 0, cli.stdout + cli.stderr
    a, b = root / "sel-route", root / "sel-cli"
    assert _tree(a) == _tree(b) == ["NiO.mcif", "README.txt", "magnetic_ordering.json", "workflow_spec.json"]
    for f in ("NiO.mcif", "magnetic_ordering.json", "workflow_spec.json"):
        assert filecmp.cmp(a / f, b / f, shallow=False), f
    norm = lambda lines, d: [x.replace(str(d), "D") for x in lines]          # noqa: E731
    assert norm(got["lines"], a) == norm(cli.stdout.splitlines(), b)
    assert got["dest"] == "sel-route" and got["spec"] == "sel-route/workflow_spec.json"


def test_ticked_orderings_are_what_is_copied(served):
    root, base, _ = served
    st, _, got = _copy(base, path=DB, id="NiO", dest="ticked", chosen=["AFM-2", "FM"])
    assert st == 200, got
    assert _tree(root / "ticked") == ["NiO/AFM-2/NiO.mcif", "NiO/FM/NiO.mcif", "NiO/magnetic_orderings.json",
                                      "README.txt"]


def test_a_left_out_run_comes_back_as_its_line(served):
    root, base, _ = served
    st, _, got = _copy(base, path=XDB, id="NiO", dest="left", rule="lowest")
    assert st == 200, got
    assert ("NiO: the lowest energy is AFM-1, ended ferromagnetic; not selected. "
            "Next: AFM-2.") in got["lines"]


@pytest.mark.parametrize("dest, status", [("../outside", 403), (".hidden/sel", 403), ("full", 400)])
def test_a_destination_it_must_not_write_is_refused(served, dest, status):
    root, base, _ = served
    (root / "full").mkdir(exist_ok=True)
    (root / "full" / "keep.txt").write_text("keep", encoding="utf-8")
    st, _, got = _copy(base, path=DB, id="NiO", dest=dest, rule="lowest")
    assert st == status, got
    assert not (root.parent / "outside").exists() and not (root / ".hidden").exists()
    assert _tree(root / "full") == ["keep.txt"] and (root / "full" / "keep.txt").read_text(encoding="utf-8") == "keep"
    if dest == "full":
        assert "is not empty: give an empty or new folder" in str(got)


def test_a_file_that_is_not_a_database_is_refused(served):
    root, base, _ = served
    st, _, got = _copy(base, path="notadb/materials.db", id="NiO", dest="nodb", rule="lowest")
    assert st == 400 and "is not a MACE materials database" in str(got), got
    assert not (root / "nodb").exists()


def test_a_study_cannot_have_a_file_outside_the_folder_copied(served):
    """A study file that names a "magnetic CIF" outside the served folder, hidden, or a link that leads out: nothing of
    it lands in the copy, and the line says so."""
    root, base, tmp = served
    study = root / "x" / R.QE_NIO / "magnetic_orderings.json"
    was = study.read_text(encoding="utf-8")
    (tmp / "secret.txt").write_text("DUMMYsecret\n", encoding="utf-8")
    (root / ".hid").mkdir()
    (root / ".hid" / "secret.txt").write_text("DUMMYsecret\n", encoding="utf-8")
    link = study.parent / "link.mcif"
    link.symlink_to(tmp / "secret.txt")
    try:
        for i, named in enumerate((tmp / "secret.txt", root / ".hid" / "secret.txt", "link.mcif")):
            doc = json.loads(was)
            for o in doc["orderings"]:
                if o.get("structure"):
                    o["structure"] = str(named)
            study.write_text(json.dumps(doc), encoding="utf-8")
            st, _, got = _copy(base, path=XDB, id="NiO", dest=f"stolen{i}", rule="all")
            assert st == 200 and got["written"] == {}, got
            assert any("its magnetic CIF is outside the open folder or hidden: not copied" in x for x in got["lines"])
            assert not (root / f"stolen{i}").exists()
    finally:
        study.write_text(was, encoding="utf-8")
        link.unlink()
