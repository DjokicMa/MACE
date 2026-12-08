"""U-402 (UXR-CLI-138): ``outputs_scan`` and ``output_summary`` of the real ``mace mcp`` over stdio carry, for every
run of every code, the four fields Quantum ESPRESSO's and LAMMPS's rows carry: ``code``, ``outcome``, ``calc_kind``
and ``error_class``. CRYSTAL's rows join ``runs`` (its ``counts`` and ``outputs`` stay); no new name.

Sources: the corpus's ``OPT/1_dia_opt_BULK_OPTGEOM.out`` (a finished OPT: "OPT END - CONVERGED"), the example
suite's Quantum ESPRESSO SP of diamond; the expected kind and class are each code's own (``classify``,
``calc_kind_of_output``), read in this process."""
import shutil

import pytest

import test_mcp_server as M

FOUR = ("code", "outcome", "calc_kind", "error_class")
QE_SP = M.REPO_ROOT / "examples" / "suite" / "qe" / "2-dense-3d" / "diamond" / "SP" / \
    "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "root"
    (root / "cr").mkdir(parents=True)
    out = M._corpus("OPT", "1_dia_opt_BULK_OPTGEOM.out")
    shutil.copyfile(out, root / "cr" / out.name)
    if QE_SP.is_file():
        (root / "qe").mkdir()
        shutil.copyfile(QE_SP, root / "qe" / QE_SP.name)
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    c.root = root
    yield c
    assert c.close() == 0


def test_outputs_scan_lists_every_code_with_the_four_fields(client):
    r = client.call("outputs_scan", {"directory": ".", "recursive": True})
    assert not r["isError"], r
    out = r["structuredContent"]
    assert out["counts"] == {"complete": 1} and out["outputs"] == {"complete": ["cr/1_dia_opt_BULK_OPTGEOM.out"]}
    for row in out["runs"]:
        assert all(k in row for k in FOUR), row
    crystal = [row for row in out["runs"] if row["path"] == "cr/1_dia_opt_BULK_OPTGEOM.out"]
    assert len(crystal) == 1, out["runs"]
    assert {k: crystal[0][k] for k in FOUR} == {"code": "crystal", "outcome": "completed", "calc_kind": "OPT",
                                                "error_class": None}
    assert out["n_outputs"] == len(out["runs"]) == 1 + QE_SP.is_file()
    assert out["by_code"]["crystal"] == 1


def test_a_crystal_summary_carries_the_four_fields(client):
    r = client.call("output_summary", {"path": "cr/1_dia_opt_BULK_OPTGEOM.out"})
    assert not r["isError"], r
    out = r["structuredContent"]
    assert {k: out[k] for k in FOUR} == {"code": "crystal", "outcome": "completed", "calc_kind": "OPT",
                                         "error_class": None}
    assert out["status"] == "complete" and out["complete"] is True       # the old fields stay
