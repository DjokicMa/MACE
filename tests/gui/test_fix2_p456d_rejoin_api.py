"""RF456-R2-4 (20a, F456-68 "every route"): CRYSTAL GUI Setup reads the rejoin setting's folder file beside the CIF, as
QE Setup and ``mace convert`` run in the CIF's folder do, not the folder file of the GUI's working folder.

R2's probe (``rev-fix-p456/r2/rejoin_probe.py``) as a test: ``pair_far.cif`` (two N2 20 Å apart inside the 30 Å cell,
10 Å apart across the c face: ``test_rejoin_setup_api``'s hand values) in ``sub/`` with a ``mace-folder.toml``
``[setup] rejoin = "nearest"`` beside it, the GUI serving the folder one up. ``mace convert`` run in ``sub/`` joins
them (10 Å, nearest); the CRYSTAL pane must write the same atoms, and QE Setup's default line names that file."""
import shutil

import pytest

from test_rejoin_setup_api import PAIR, QE_SP, _apart, _cli_deck, _distances, _pane, _rows
from test_code_setup_api import form


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    import submit_util as SU
    tmp = tmp_path_factory.mktemp("rejoin_sub")
    s = SU.Served(tmp, MACE_SITE_CONFIG="none")
    sub = s.root / "sub"
    sub.mkdir()
    shutil.copyfile(PAIR, sub / PAIR.name)
    (sub / "mace-folder.toml").write_text('[setup]\nrejoin = "nearest"\n')
    try:
        yield s
    finally:
        s.stop()


def test_crystal_setup_reads_the_folder_file_beside_the_cif(served, tmp_path):
    pytest.importorskip("ase", reason="GUI Setup reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    sub = served.root / "sub"
    res = _pane(served, "sub/" + PAIR.name, "MOLECULE")
    # mace convert in the CIF's folder (the folder file beside it): the CLI's deck of the same settings file
    cli = tmp_path / "cli"
    shutil.copytree(sub, cli)
    want = _cli_deck(cli, cli / PAIR.name, res["json_text"], "deck")
    assert _apart(want) == 10.0, "mace convert in the CIF's folder: nearest"
    assert _apart(res["deck"]) == 10.0 and _distances(res["deck"]) == _distances(want)


def test_crystal_setup_s_rows_name_the_folder_file_beside_the_cif(served):
    """The CRYSTAL pane's two rows: the default the folder file gives (nearest, and MACE's 2.5 Å margin) and where it
    comes from, in QE Setup's words (the badge reads "Default nearest · from the folder (setup.rejoin in …)")."""
    pytest.importorskip("ase", reason="GUI Setup reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    res = _pane(served, "sub/" + PAIR.name, "MOLECULE")
    rows = {f["id"]: f for f in res["form"] if f["id"] in ("rejoin", "rejoin_margin")}
    toml = served.root / "sub" / "mace-folder.toml"
    assert (rows["rejoin"]["default"], rows["rejoin"]["source"]) == (
        "nearest", "from the folder (setup.rejoin in %s)" % toml)
    assert (rows["rejoin_margin"]["default"], rows["rejoin_margin"]["source"]) == ("2.5", "MACE")


def test_qe_setup_s_default_line_names_the_same_file(served):
    pytest.importorskip("ase", reason="GUI Setup reads CIF files with ASE")
    status, f = form(served.root, QE_SP, path="sub/" + PAIR.name)
    assert status == 200, f
    line = _rows(f)["rejoin"]["default"]["line"]
    assert line == "Default 2 - nearest · from the folder (setup.rejoin in %s)" % (served.root / "sub" / "mace-folder.toml")
