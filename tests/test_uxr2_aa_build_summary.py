"""The folder build's closing lines agree with each other (U-381, CLIb-32).

"N failed outputs" counted the outputs that could not be read, which a user reads as failed runs; a folder of
failed runs only said "Files processed: 0" and "0 materials (4 new)" beside "Materials processed: 4"; one material
was "1 materials". Now "could not be read" names what it counts, a failed run that was recorded says so after the
new count, the materials are those of every row written (a failed run's too), plurals are real, and "Files
processed" counts the outputs read (new + changed + re-extracted + could not be read). Through mace_cli on copies of
the example suite's outputs and the corpus's four failed runs.
"""
import shutil

import pytest

from test_uxr2_aa_util import CORPUS, SUITE, age, build, unpack


def _closing(p):
    lines = [ln.strip() for ln in p.stdout.splitlines()]
    files = [ln for ln in lines if ln.startswith("Files processed:")]
    done = [ln for ln in lines if ln.startswith("Database updated:")]
    assert len(files) == 1 and len(done) == 1, p.stdout[-3000:]
    return files[0], done[0]


def test_every_output_read(tmp_path):
    first = unpack(SUITE / "2-dense-3d" / "diamond" / "SP", tmp_path / "first" / "diamond" / "SP").parents[1]
    two = tmp_path / "two"
    for parts in (("2-dense-3d", "diamond", "OPT"), ("2-dense-3d", "diamond", "FREQ"), ("3-slab-2d", "hBN", "OPT"),
                  ("3-slab-2d", "hBN", "FREQ")):
        unpack(SUITE.joinpath(*parts), two.joinpath(*parts[1:]))
    age(tmp_path)
    build(tmp_path, first, tmp_path / "m.db")
    assert _closing(build(tmp_path, two, tmp_path / "m.db")) == (
        "Files processed: 4", "Database updated: 4 new, 0 changed, 0 could not be read; 2 materials (1 new)")


def test_an_output_that_could_not_be_read(tmp_path):
    d = tmp_path / "runs"
    for parts in (("2-dense-3d", "diamond", "OPT"), ("2-dense-3d", "diamond", "FREQ"), ("3-slab-2d", "hBN", "OPT")):
        unpack(SUITE.joinpath(*parts), d.joinpath(*parts[1:]))
    sp = unpack(SUITE / "3-slab-2d" / "hBN" / "SP", d / "hBN" / "SP") / "hBN_sp.out"
    text = sp.read_bytes()
    sp.write_bytes(text[:200] + bytes([255]) + text[200:])        # not UTF-8: the extractor cannot read it
    age(tmp_path)
    p = build(tmp_path, d, tmp_path / "m.db")
    assert "Error reading file" in p.stdout
    assert _closing(p) == (
        "Files processed: 4", "Database updated: 3 new, 0 changed, 1 could not be read; 2 materials (2 new)")


@pytest.mark.skipif(not (CORPUS / "FAILED_QA").is_dir(), reason="needs the test/ corpus")
def test_failed_runs_only(tmp_path):
    d = shutil.copytree(CORPUS / "FAILED_QA", tmp_path / "failed")
    p = build(tmp_path, d, tmp_path / "m.db")
    assert p.stdout.count("run recorded as failed") == 4
    assert _closing(p) == (
        "Files processed: 4",
        "Database updated: 4 new (4 failed runs: recorded, no values to extract), 0 changed, 0 could not be read; "
        "4 materials (4 new)")


def test_one_of_each_is_singular():
    from mace.utils import db_build
    assert db_build.summary_message({"new": 1, "changed": 0, "failed_runs": 1, "materials": 1, "materials_new": 1}) \
        == ("Database updated: 1 new (1 failed run: recorded, no values to extract), 0 changed, 0 could not be read; "
            "1 material (1 new)")
    # the re-extracted and skipped counts keep their places, the compressed outputs' sentence stays last
    assert db_build.summary_message({"new": 0, "changed": 2, "reextracted": 3, "failed_outputs": 2, "materials": 2,
                                     "materials_new": 0, "skipped_outputs": 1, "compressed_outputs": 1}) \
        == ("Database updated: 0 new, 2 changed, 3 re-extracted, 2 could not be read; 2 materials (0 new); 1 skipped. "
            "Skipped 1 compressed output (.xz). mace examples hydrate unpacks the example suite; elsewhere unpack "
            "them first.")
