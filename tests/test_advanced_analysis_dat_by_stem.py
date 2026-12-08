"""The advanced BAND/DOSS analysis reads only the output's own .DAT files.

CrystalPropertyExtractor._extract_advanced_band_dos_analysis took the FIRST
*.BAND.DAT and *.DOSS.DAT in the output's directory, so in a directory that
holds several calculations an output was classified, and given effective
masses, from another material's band structure. The files are now matched to
the output by stem: ``<stem>.BAND.DAT`` (the run's own), else the BAND/DOSS
run of the same parent (``<base>_band.BAND.DAT`` / ``<base>.BAND.DAT``, where
``<base>`` is the stem without a ``_band``/``_doss`` suffix). Two candidates
of the same rank are ambiguous and skipped, not guessed between.

Driven through the public extract_all_properties on synthetic files.
"""
from pathlib import Path

import pytest

from mace.utils import advanced_electronic_analyzer as aea
from mace.utils.property_extractor import CrystalPropertyExtractor

OUT = """\
 *******************************************************************************
 *                               CRYSTAL23                                     *
 *******************************************************************************
 SYNTHETIC TEST OUTPUT
 == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -1.0000000000000E+01 CYCLES  10
"""


@pytest.fixture
def seen(monkeypatch):
    calls = []

    def analyze(self, band_file=None, doss_file=None, n_atoms=None):
        calls.append((band_file and Path(band_file).name, doss_file and Path(doss_file).name))
        return {"analysis_method": "stub"}

    monkeypatch.setattr(aea.AdvancedElectronicAnalyzer, "analyze_material", analyze)
    return calls


def _extract(tmp_path, out_name, dats):
    # in a folder of its own: a BAND run's DOSS is also looked for in the
    # folders beside its folder, and tmp_path's are other tests' (pytest's basetemp)
    run = tmp_path / "run"
    run.mkdir()
    for name in dats:
        (run / name).write_text("# synthetic\n")
    out = run / out_name
    out.write_text(OUT)
    return CrystalPropertyExtractor(db_path=None, enable_tracking=False).extract_all_properties(out)


def test_another_materials_dat_files_are_not_used(tmp_path, seen):
    """Before: mat.out analyzed with other_band.BAND.DAT / other_doss.DOSS.DAT."""
    props = _extract(tmp_path, "mat.out", ["other_band.BAND.DAT", "other_doss.DOSS.DAT"])
    assert seen == []
    # nothing analyzed: no band-analysis keys (1.1.6 stores no constant
    # advanced_analysis_available = False)
    assert not [k for k in props if k.startswith(("advanced_analysis", "band_file", "doss_file"))]


def test_the_outputs_own_files_are_used_whatever_sorts_first(tmp_path, seen):
    _extract(tmp_path, "mat_band.out", ["aaa_band.BAND.DAT", "aaa_doss.DOSS.DAT",
                                        "mat_band.BAND.DAT", "mat_doss.DOSS.DAT"])
    assert seen == [("mat_band.BAND.DAT", "mat_doss.DOSS.DAT")]


def test_an_sp_output_finds_its_band_and_doss_children(tmp_path, seen):
    _extract(tmp_path, "mat.out", ["mat_band.BAND.DAT", "mat_doss.DOSS.DAT",
                                   "mat2_band.BAND.DAT"])
    assert seen == [("mat_band.BAND.DAT", "mat_doss.DOSS.DAT")]


def test_the_runs_own_file_wins_over_a_sibling(tmp_path, seen):
    _extract(tmp_path, "mat_band.out", ["mat_band.BAND.DAT", "mat.BAND.DAT"])
    assert seen == [("mat_band.BAND.DAT", None)]


def test_ambiguous_files_are_skipped(tmp_path, seen):
    props = _extract(tmp_path, "mat_doss.out",
                     ["mat_band.BAND.DAT", "mat.BAND.DAT", "mat_doss.DOSS.DAT"])
    assert seen == [(None, "mat_doss.DOSS.DAT")]
    assert "mat_band.BAND.DAT" in props["advanced_analysis_note"]
    assert "mat.BAND.DAT" in props["advanced_analysis_note"]


def test_the_doss_run_beside_the_band_run_is_used(tmp_path, seen):
    (tmp_path / "DOSS").mkdir()
    (tmp_path / "DOSS" / "mat_doss.DOSS.DAT").write_text("# synthetic\n")
    _extract(tmp_path, "mat_band.out", ["mat_band.BAND.DAT"])
    assert seen == [("mat_band.BAND.DAT", "mat_doss.DOSS.DAT")]


def test_the_doss_run_is_found_beyond_2000_folders(tmp_path, seen):
    """Before: only the first 2000 folders beside the run's, in the file
    system's order, were scanned, so the one DOSS run could be cut (CI, in
    pytest's basetemp). Ruling A12 (a): every folder is scanned, still
    requiring exactly one match."""
    for i in range(2000):
        (tmp_path / f"d{i:04d}").mkdir()
    (tmp_path / "DOSS").mkdir()
    (tmp_path / "DOSS" / "mat_doss.DOSS.DAT").write_text("# synthetic\n")
    _extract(tmp_path, "mat_band.out", ["mat_band.BAND.DAT"])
    assert seen == [("mat_band.BAND.DAT", "mat_doss.DOSS.DAT")]


def test_two_doss_runs_beyond_2000_folders_are_ambiguous(tmp_path, seen):
    """Two matching DOSS runs beside the run's: neither is guessed."""
    for i in range(2000):
        (tmp_path / f"d{i:04d}").mkdir()
    for name in ("DOSS", "zzz_DOSS"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "mat_doss.DOSS.DAT").write_text("# synthetic\n")
    _extract(tmp_path, "mat_band.out", ["mat_band.BAND.DAT"])
    assert seen == [("mat_band.BAND.DAT", None)]
