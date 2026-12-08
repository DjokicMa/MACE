"""The DB build's completeness bit, pinned as it is today (P3-B1, no product edit).

``db_build.classify`` decides complete / incomplete from
``completion_checker.categorize_output_file`` and ``startswith("complete")``. The
backend's ``CrystalRead.classify`` gives the same bit through ``bucket_outcome``;
PQ-G (W16) routes the build on it. Until then the call stays, because building
CRYSTAL's capability record imports seekpath and a ``CodeUnavailable`` from it is
not an ``OSError``, so it would abort the whole build. These tests pin that the two
bits agree for every bucket, the unrouted state, and the rows of one real suite
folder."""
import ast
import inspect
import json
from pathlib import Path

import pytest

import mace.completion_checker as CC
from mace import examples_suite as ES
from mace.utils import db_build

# The rows of 2-dense-3d/diamond through classify(..., register=True, scan_dir=...), paths relative. Every run is
# filed under diamond: its CPHF, ELASTIC, EOS, QHA and phonon runs too (the material-id rule's module run words).
# CRY-PROP-a's and -b's runs added (V1-P456): the PATO and POTM runs, COOP, XFAC, and SPOLBP's cell (its SCFs
# are SP; diamond_ref and diamond_disp as SPOLBP_SYSTEMS name them).
SUITE_ROWS = json.loads("""[
{"file": "BAND/diamond_band.out", "class": "new", "material_id": "diamond", "calc_type": "BAND", "calc_id": null, "size": 263823},
{"file": "CHARGE+POTENTIAL/diamond_charge+potential.out", "class": "new", "material_id": "diamond", "calc_type": "CHARGE+POTENTIAL", "calc_id": null, "size": 9752},
{"file": "CHARGE+POTENTIAL/diamond_charge_pato.out", "class": "new", "material_id": "diamond", "calc_type": "CHARGE+POTENTIAL", "calc_id": null, "size": 10327},
{"file": "CHARGE+POTENTIAL/diamond_potential.out", "class": "new", "material_id": "diamond", "calc_type": "CHARGE+POTENTIAL", "calc_id": null, "size": 9525},
{"file": "COOP/diamond_coop.out", "class": "new", "material_id": "diamond", "calc_type": "COOP", "calc_id": null, "size": 696441},
{"file": "CPHF/diamond_cphf.out", "class": "new", "material_id": "diamond", "calc_type": "CPHF", "calc_id": null, "size": 47322},
{"file": "DOSS/diamond_doss.out", "class": "new", "material_id": "diamond", "calc_type": "DOSS", "calc_id": null, "size": 553549},
{"file": "ELASTIC/diamond_elastic.out", "class": "new", "material_id": "diamond", "calc_type": "ELASTIC", "calc_id": null, "size": 46314},
{"file": "EOS/diamond_eos.out", "class": "new", "material_id": "diamond", "calc_type": "EOS", "calc_id": null, "size": 328914},
{"file": "FREQ/diamond_freq.out", "class": "new", "material_id": "diamond", "calc_type": "FREQ", "calc_id": null, "size": 247566},
{"file": "OPT/diamond_opt.out", "class": "new", "material_id": "diamond", "calc_type": "OPT", "calc_id": null, "size": 61419},
{"file": "ORBITALS/diamond_orbitals.out", "class": "new", "material_id": "diamond", "calc_type": "ORBITALS", "calc_id": null, "size": 9782},
{"file": "PHONON_BAND/diamond_phonon_band.out", "class": "new", "material_id": "diamond", "calc_type": "FREQ", "calc_id": null, "size": 296084},
{"file": "PHONON_DOS/diamond_phonon_dos.out", "class": "new", "material_id": "diamond", "calc_type": "FREQ", "calc_id": null, "size": 100015},
{"file": "QHA/diamond_qha.out", "class": "new", "material_id": "diamond", "calc_type": "QHA", "calc_id": null, "size": 676871},
{"file": "SP/diamond_sp.out", "class": "new", "material_id": "diamond", "calc_type": "SP", "calc_id": null, "size": 38712},
{"file": "SPOLBP/diamond_disp_sp.out", "class": "new", "material_id": "diamond_disp", "calc_type": "SP", "calc_id": null, "size": 73128},
{"file": "SPOLBP/diamond_disp_spolbp.out", "class": "new", "material_id": "diamond_disp", "calc_type": "SPOLBP", "calc_id": null, "size": 10303},
{"file": "SPOLBP/diamond_disp_spolbp_pol.out", "class": "new", "material_id": "diamond_disp", "calc_type": "SPOLBP", "calc_id": null, "size": 45486},
{"file": "SPOLBP/diamond_disp_spolbp_ref.out", "class": "new", "material_id": "diamond_disp", "calc_type": "SPOLBP", "calc_id": null, "size": 45486},
{"file": "SPOLBP/diamond_ref_sp.out", "class": "new", "material_id": "diamond_ref", "calc_type": "SP", "calc_id": null, "size": 78303},
{"file": "TRANSPORT/diamond_transport.out", "class": "new", "material_id": "diamond", "calc_type": "TRANSPORT", "calc_id": null, "size": 57972},
{"file": "XFAC/diamond_xfac.out", "class": "new", "material_id": "diamond", "calc_type": "XFAC", "calc_id": null, "size": 12284}
]""")


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    return ES.copy_suite(tmp_path_factory.mktemp("dbc") / "s")


def _buckets():
    return sorted(CC.initialize_buckets())


@pytest.mark.parametrize("bucket", _buckets())
def test_complete_bit_matches_backend_for_every_bucket(bucket, suite, tmp_path, monkeypatch):
    from mace.codes.crystal.read import bucket_outcome
    src = suite / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.out"
    p = tmp_path / "x.out"
    p.write_bytes(src.read_bytes())
    monkeypatch.setattr(CC, "categorize_output_file", lambda path: (bucket, None))
    complete = bucket_outcome(bucket)[0] == "completed"
    # With no database and no register, a complete output is untracked, anything else incomplete.
    want_class = db_build.NOT_TRACKED if complete else "incomplete"
    want_type = db_build._calc_type(p) if complete else None
    row = db_build.classify([p], tmp_path / "none.db")[0]
    assert (row["class"], row["calc_type"]) == (want_class, want_type)
    assert complete == bucket.startswith("complete")


def test_classify_stays_on_categorize_output_file():
    tree = ast.parse(inspect.getsource(db_build.classify))
    imported = [a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                and n.module == "mace.completion_checker" for a in n.names]
    called = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    starts = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and n.func.attr == "startswith"
              and n.args and isinstance(n.args[0], ast.Constant)]
    assert "categorize_output_file" in imported and "categorize_output_file" in called
    assert "complete" in starts
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "for_output"]


def test_suite_folder_rows(suite, tmp_path):
    f = suite / "2-dense-3d" / "diamond"
    rows = db_build.classify(sorted(f.rglob("*.out")), tmp_path / "none.db", register=True, scan_dir=f)
    got = [dict(r, file=str(Path(r["file"]).relative_to(f))) for r in rows]
    assert got == SUITE_ROWS
