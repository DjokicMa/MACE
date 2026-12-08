"""`mace opt2cif`: two outputs never share a CIF, and a CIF beside its output that MACE did not write is kept
(NAMES-d1a rows 1 and 2; Upgrading sentences S-64 and S-61).

Row 1, before: `mace opt2cif . --output-dir cifs` over `A/NiO.out` and `B/NiO.out` printed "[1/2] ./A/NiO.out ->
cifs/NiO.cif", "[2/2] ./B/NiO.out -> cifs/NiO.cif", "Converted 2, skipped 0", exit status 0: one `cifs/NiO.cif`, B's.
Now the two outputs are named apart by their folders (`NiO_A.cif`, `NiO_B.cif`), the table of names is printed first,
and the output folder keeps a small record, `.mace_names.json`, of which output wrote which file, so a later run of
one of them rewrites its own file only. Outputs whose file names differ (`NiO_opt.out`, `NiO_sp.out`) are written as
before and print no table.

Row 2, before: `mace opt2cif NiO.out` beside a source `NiO.cif` replaced it, printed nothing and ended with 0. Now
`NiO.cif` is written when it does not exist, when the record names this output as its writer, when its bytes are what
this run writes (a CIF an earlier `mace opt2cif` wrote; then recorded), or with --overwrite; else it is kept, said in
one line, and that output counts as failed (exit status 1) while the others go on.

Every run is `mace_cli opt2cif` as a subprocess on the example suite's outputs (unpacked from their .xz); the system's
temporary folder is moved out of the test's folders, so they are not MACE stages.
"""
import hashlib
import json
import lzma
import shutil

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

pytest.importorskip("ase")

SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND_OPT = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.out.xz"
DIAMOND_SP = SUITE / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.out.xz"
HBN_OPT = SUITE / "3-slab-2d" / "hBN" / "OPT" / "hBN_opt.out.xz"
SOURCE_CIF = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
RECORD = ".mace_names.json"
KEPT = ("NiO.cif exists and MACE has no record of writing it: kept. Give --overwrite to replace it (once, for a CIF "
        "an earlier MACE wrote), or --output-dir DIR.")
# `mace opt2cif . --output-dir cifs` at the base over the suite's diamond OPT and SP outputs named NiO_opt.out and
# NiO_sp.out (the same bytes in 1.1.6)
BASE_SHA256 = {"NiO_opt.cif": "73b9a730a1f6a6ee3a29b2737415e30e1a949a5b43bfd9989036153dad0afaa7",
               "NiO_sp.cif": "2ff09bbb8b633ccbe2930799317625431811c63ca35dea6b28f455ee5206fe36"}


def unpack(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(src) as fh:
        dst.write_bytes(fh.read())
    return dst


def project(path):
    """A/NiO.out (diamond) and B/NiO.out (hBN): one name, two structures."""
    unpack(DIAMOND_OPT, path / "A" / "NiO.out")
    unpack(HBN_OPT, path / "B" / "NiO.out")
    return path


def opt2cif(tmp_path, folder, *args):
    tmp = tmp_path / "systmp"
    tmp.mkdir(exist_ok=True)
    return run_mace("opt2cif", *args, cwd=folder,
                    env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none", TMPDIR=str(tmp)), stdin=None)


def cell(path):
    return [ln for ln in path.read_text().splitlines() if ln.startswith("_cell_length")]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(folder):
    return json.loads((folder / RECORD).read_text())["names"]


def cifs(folder):
    return sorted(p.name for p in folder.glob("*.cif"))


def test_two_outputs_of_one_name_are_written_apart(tmp_path):
    p = project(tmp_path / "p")
    proc = opt2cif(tmp_path, p, ".", "--output-dir", "cifs")
    out = proc.stdout
    assert proc.returncode == 0, out + proc.stderr
    assert cifs(p / "cifs") == ["NiO_A.cif", "NiO_B.cif"], out
    lines = out.splitlines()
    assert "Inputs: 2 files." in lines, out
    assert any("A/NiO.out" in ln and "NiO_A" in ln and "2 files are named NiO: each gets its folder" in ln
               for ln in lines), out
    assert lines.index("Inputs: 2 files.") < next(i for i, ln in enumerate(lines) if " -> " in ln), out
    # each file holds its own output's cell
    alone = tmp_path / "alone"
    unpack(HBN_OPT, alone / "NiO.out")
    assert opt2cif(tmp_path, alone, "NiO.out").returncode == 0
    assert cell(p / "cifs" / "NiO_B.cif") == cell(alone / "NiO.cif")
    assert cell(p / "cifs" / "NiO_A.cif") != cell(p / "cifs" / "NiO_B.cif")
    assert record(p / "cifs") == {"NiO_A.cif": {"source": "../A/NiO.out", "sha256": sha(p / "A" / "NiO.out")},
                                  "NiO_B.cif": {"source": "../B/NiO.out", "sha256": sha(p / "B" / "NiO.out")}}


def test_a_later_run_of_one_output_rewrites_its_own_file_only(tmp_path):
    p = project(tmp_path / "p")
    assert opt2cif(tmp_path, p, ".", "--output-dir", "cifs").returncode == 0
    a_bytes = (p / "cifs" / "NiO_A.cif").read_bytes()
    (p / "cifs" / "NiO_B.cif").write_text("edited by hand\n")
    proc = opt2cif(tmp_path, p, "B/NiO.out", "--output-dir", "cifs")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert cifs(p / "cifs") == ["NiO_A.cif", "NiO_B.cif"], proc.stdout
    assert (p / "cifs" / "NiO_A.cif").read_bytes() == a_bytes
    assert (p / "cifs" / "NiO_B.cif").read_text().startswith("data_NiO_B\n")


def test_two_file_names_of_one_material_are_written_as_before_with_no_table(tmp_path):
    p = tmp_path / "p"
    unpack(DIAMOND_OPT, p / "NiO_opt.out")
    unpack(DIAMOND_SP, p / "NiO_sp.out")
    proc = opt2cif(tmp_path, p, ".", "--output-dir", "cifs")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Inputs:" not in proc.stdout and "Runs as" not in proc.stdout, proc.stdout
    assert {n: sha(p / "cifs" / n) for n in cifs(p / "cifs")} == BASE_SHA256
    assert sorted(x.name for x in (p / "cifs").iterdir()) == [RECORD, RECORD + ".lock", "NiO_opt.cif", "NiO_sp.cif"]


def test_one_output_replaces_a_file_nobody_recorded_and_records_it(tmp_path):
    p = tmp_path / "p"
    unpack(DIAMOND_OPT, p / "C" / "NiO.out")
    (p / "cifs").mkdir()
    (p / "cifs" / "NiO.cif").write_text("written before 1.2.0\n")
    proc = opt2cif(tmp_path, p, "C/NiO.out", "--output-dir", "cifs")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert cifs(p / "cifs") == ["NiO.cif"] and "Inputs:" not in proc.stdout, proc.stdout
    assert (p / "cifs" / "NiO.cif").read_text().startswith("data_NiO\n")
    assert record(p / "cifs") == {"NiO.cif": {"source": "../C/NiO.out", "sha256": sha(p / "C" / "NiO.out")}}


def test_two_outputs_keep_a_file_nobody_recorded(tmp_path):
    p = tmp_path / "p"
    unpack(DIAMOND_OPT, p / "C" / "NiO.out")
    unpack(HBN_OPT, p / "D" / "NiO.out")
    (p / "cifs").mkdir()
    (p / "cifs" / "NiO.cif").write_text("written before 1.2.0\n")
    proc = opt2cif(tmp_path, p, "C/NiO.out", "D/NiO.out", "--output-dir", "cifs")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert cifs(p / "cifs") == ["NiO.cif", "NiO_C.cif", "NiO_D.cif"], proc.stdout
    assert (p / "cifs" / "NiO.cif").read_text() == "written before 1.2.0\n"
    assert ("Note: cifs/NiO.cif exists and MACE has no record of what wrote it; C/NiO.out is written as "
            "cifs/NiO_C.cif") in proc.stdout.splitlines(), proc.stdout


def test_a_name_given_with_name(tmp_path):
    p = project(tmp_path / "p")
    proc = opt2cif(tmp_path, p, ".", "--output-dir", "cifs", "--name", "B/NiO.out=NiO_hp")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert cifs(p / "cifs") == ["NiO.cif", "NiO_hp.cif"], proc.stdout
    assert any("NiO_hp" in ln and "named by you" in ln for ln in proc.stdout.splitlines()), proc.stdout
    assert (p / "cifs" / "NiO_hp.cif").read_text().startswith("data_NiO_hp\n")


def test_dry_run_prints_the_table_and_writes_nothing(tmp_path):
    p = project(tmp_path / "p")
    proc = opt2cif(tmp_path, p, ".", "--output-dir", "cifs", "--dry-run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Inputs: 2 files." in proc.stdout.splitlines(), proc.stdout
    assert any("Would create: cifs/NiO_B.cif" in ln for ln in proc.stdout.splitlines()), proc.stdout
    assert not (p / "cifs").exists() or not list((p / "cifs").iterdir())


def test_a_project_moved_elsewhere_keeps_its_names(tmp_path):
    p = project(tmp_path / "p")
    assert opt2cif(tmp_path, p, ".", "--output-dir", "cifs").returncode == 0
    q = tmp_path / "elsewhere" / "q"
    shutil.copytree(p, q)
    proc = opt2cif(tmp_path, q, "B/NiO.out", "--output-dir", "cifs")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert cifs(q / "cifs") == ["NiO_A.cif", "NiO_B.cif"], proc.stdout


# ---------------------------------------------------------------------------------------------- row 2

def beside(path):
    """NiO.out with a source NiO.cif beside it that MACE did not write."""
    unpack(DIAMOND_OPT, path / "NiO.out")
    shutil.copy(SOURCE_CIF, path / "NiO.cif")
    return path


def converted(tmp_path, name):
    """The CIF `mace opt2cif` writes for the diamond output named NiO.out, made in a folder of its own."""
    d = tmp_path / name
    unpack(DIAMOND_OPT, d / "NiO.out")
    assert opt2cif(tmp_path, d, "NiO.out").returncode == 0
    return (d / "NiO.cif").read_bytes()


def test_a_cif_beside_the_output_that_mace_did_not_write_is_kept(tmp_path):
    d = beside(tmp_path / "d")
    before = sha(d / "NiO.cif")
    proc = opt2cif(tmp_path, d, "NiO.out")
    assert sha(d / "NiO.cif") == before
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert any(ln.endswith(KEPT) for ln in proc.stdout.splitlines()), proc.stdout
    assert not (d / RECORD).exists()


def test_the_other_outputs_go_on(tmp_path):
    d = beside(tmp_path / "d")
    unpack(DIAMOND_SP, d / "NiO_sp.out")
    before = sha(d / "NiO.cif")
    proc = opt2cif(tmp_path, d, ".")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert sha(d / "NiO.cif") == before and (d / "NiO_sp.cif").is_file()
    assert "Converted 1, skipped 0, failed 1" in proc.stdout.splitlines(), proc.stdout


def test_overwrite_replaces_it_and_then_the_record_lets_a_plain_run_replace_it(tmp_path):
    d = beside(tmp_path / "d")
    proc = opt2cif(tmp_path, d, "NiO.out", "--overwrite")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (d / "NiO.cif").read_bytes() == converted(tmp_path, "x")
    assert record(d) == {"NiO.cif": {"source": "NiO.out", "sha256": sha(d / "NiO.out")}}
    (d / "NiO.cif").write_text("edited by hand\n")
    proc = opt2cif(tmp_path, d, "NiO.out")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (d / "NiO.cif").read_bytes() == converted(tmp_path, "y")


def test_a_cif_an_earlier_opt2cif_wrote_is_taken_over_and_recorded(tmp_path):
    d = tmp_path / "d"
    unpack(DIAMOND_OPT, d / "NiO.out")
    (d / "NiO.cif").write_bytes(converted(tmp_path, "earlier"))
    proc = opt2cif(tmp_path, d, "NiO.out")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert record(d) == {"NiO.cif": {"source": "NiO.out", "sha256": sha(d / "NiO.out")}}


def test_the_record_lost_in_a_copy_is_made_again(tmp_path):
    d = tmp_path / "d"
    unpack(DIAMOND_OPT, d / "NiO.out")
    assert opt2cif(tmp_path, d, "NiO.out").returncode == 0
    e = tmp_path / "e"
    e.mkdir()
    for f in d.iterdir():
        if not f.name.startswith("."):          # cp d/* e/
            shutil.copy(f, e / f.name)
    assert not (e / RECORD).exists()
    proc = opt2cif(tmp_path, e, "NiO.out")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert record(e) == {"NiO.cif": {"source": "NiO.out", "sha256": sha(e / "NiO.out")}}


def test_a_clean_folder_is_written_as_before_and_gains_the_record(tmp_path):
    d = tmp_path / "d"
    unpack(DIAMOND_OPT, d / "NiO.out")
    proc = opt2cif(tmp_path, d, "NiO.out")
    assert proc.returncode == 0 and not proc.stdout.strip(), proc.stdout + proc.stderr
    assert sorted(x.name for x in d.iterdir()) == [RECORD, RECORD + ".lock", "NiO.cif", "NiO.out"]
    assert (d / "NiO.cif").read_text().startswith("data_NiO\n")


# ---------------------------------------------------------------------------------------------- S-56

def test_names_that_differ_only_in_case_are_one_name(tmp_path):
    # 1.1.6 wrote cifs/nio.cif and cifs/NiO.cif: one file on a file system that ignores case
    p = tmp_path / "p"
    unpack(DIAMOND_OPT, p / "A" / "nio.out")
    unpack(HBN_OPT, p / "B" / "NiO.out")
    proc = opt2cif(tmp_path, p, ".", "--output-dir", "cifs")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert cifs(p / "cifs") == ["NiO_B.cif", "nio_A.cif"], proc.stdout
    assert "Inputs: 2 files." in proc.stdout.splitlines(), proc.stdout
