"""`mace opt2d3`: two outputs never share a deck in one output folder, and a deck and a wavefunction are the
output's own, never a neighbor's (NAMES-d1a rows 3, 4 and 5; Upgrading sentences S-64 and S-67).

Before: `mace opt2d3 -i A/NiO_sp.out -t DOSS -o props`, then the same for `B/NiO_sp.out`, wrote props/NiO_doss.d3
and props/NiO_doss.f9 twice, the second over the first, each run ending with 0 (1.1.6 did the same). Now the output
folder keeps a small record, `.mace_names.json`, of which output wrote which deck, and the second output is named
apart by its folder (`NiO_B_doss.d3` with its `.f9`), with the table of names and one line first. Outputs whose
files differ by the existing rule (`NiO_opt.out`, `NiO_sp.out` side by side: `NiO_opt_doss`, `NiO_sp_doss`) are
written as before. `--name FILE=NAME` sets the name; `--dry-run` shows the names and writes nothing.

Row 4, before: `mace opt2d3 -i NiO.out -t BAND` beside `NiO2.d12` (another material) printed "Using shrink factor 16
from original D12 file" and wrote the deck with it, exit 0 (1.1.6 the same): every reader of the parent's deck took
the first `<name>*.d12` beside the output, and some took the first `_` token of the stem (`1_dia_sp.out` read
`1_other.d12`). Now a deck is the output's own when it has the output's stem, or the output's material name with one
of the calculation words MACE writes (`NiO_opt.d12`, `NiO_sp.d12`); one is taken, several stop the run with one line
(exit 1), none means what opt2d3 does without a deck (the mesh the output prints).

Row 5, before: a bare `fort.9` beside `NiO_sp.out` and `Other_sp.out` was copied as NiO_sp's wavefunction
("Copying wavefunction: fort.9 -> NiO_band.f9", exit 0; 1.1.6 the same), whichever run wrote it. Now a bare `fort.9`
or `fort.98` is used only when the folder holds one output (a SLURM log `slurm-*.out` is not one); else one note names
the file to copy it to, and the run goes on as without a wavefunction.

Every run is `mace_cli opt2d3 --non-interactive` as a subprocess on the example suite's diamond outputs (unpacked
from their .xz) with a placeholder wavefunction; the system's temporary folder is moved out of the test's folders, so
they are not MACE stages.
"""
import hashlib
import json
import lzma
import shutil

from helpers import REPO_ROOT, mace_env, run_mace

DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
RECORD = ".mace_names.json"


def deck(path, shrink=None, kind="SP"):
    """The suite's diamond deck of ``kind`` as ``path``; ``shrink`` rewrites its SHRINK (12 24 in the SP deck)."""
    text = (DIAMOND / kind / ("diamond_%s.d12" % kind.lower())).read_text()
    if shrink:
        assert "SHRINK\n12 24\n" in text
        text = text.replace("SHRINK\n12 24\n", "SHRINK\n%d %d\n" % (shrink, 2 * shrink))
    path.write_text(text)
    return path


def scf(folder, name, kind="SP", own_deck=True, wavefunction=True):
    """The suite's diamond SCF output of ``kind`` as ``folder/name`` with its deck (renamed alike) and a placeholder
    wavefunction."""
    folder.mkdir(parents=True, exist_ok=True)
    src = DIAMOND / kind / ("diamond_%s.out.xz" % kind.lower())
    with lzma.open(src) as fh:
        (folder / name).write_bytes(fh.read())
    stem = name.rsplit(".", 1)[0]
    if own_deck:
        deck(folder / (stem + ".d12"), kind=kind)
    if wavefunction:
        (folder / (stem + ".f9")).write_text("fort9 placeholder\n")
    return folder / name


def opt2d3(tmp_path, cwd, *args):
    tmp = tmp_path / "systmp"
    tmp.mkdir(exist_ok=True)
    return run_mace("opt2d3", *args, "--non-interactive", cwd=cwd,
                    env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none", TMPDIR=str(tmp)), stdin=None)


def files(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def two_folders(tmp_path):
    p = tmp_path / "p"
    scf(p / "A", "NiO_sp.out", "SP")
    scf(p / "B", "NiO_sp.out", "OPT")          # another output: other bytes, the same name
    return p


def test_two_outputs_of_one_name_get_two_decks_in_one_folder(tmp_path):
    p = two_folders(tmp_path)
    first = opt2d3(tmp_path, p, "-i", "A/NiO_sp.out", "-t", "DOSS", "-o", "props")
    assert first.returncode == 0, first.stdout + first.stderr
    a_deck = (p / "props" / "NiO_doss.d3").read_bytes()
    second = opt2d3(tmp_path, p, "-i", "B/NiO_sp.out", "-t", "DOSS", "-o", "props")
    assert second.returncode == 0, second.stdout + second.stderr
    assert files(p / "props") == [RECORD, RECORD + ".lock", "NiO_B_doss.d3", "NiO_B_doss.f9", "NiO_B_doss.handoff",
                                  "NiO_doss.d3", "NiO_doss.f9", "NiO_doss.handoff"], second.stdout
    assert (p / "props" / "NiO_doss.d3").read_bytes() == a_deck
    lines = second.stdout.splitlines()
    assert ("Note: props/NiO_doss.d3 was written from A/NiO_sp.out; B/NiO_sp.out is written as "
            "props/NiO_B_doss.d3") in lines, second.stdout
    assert "Inputs: 1 file." in lines, second.stdout
    record = json.loads((p / "props" / RECORD).read_text())["names"]
    assert record["NiO_doss.d3"]["source"] == "../A/NiO_sp.out"
    assert record["NiO_B_doss.d3"]["source"] == "../B/NiO_sp.out"
    # each output again: its own deck, nothing new
    for out in ("A/NiO_sp.out", "B/NiO_sp.out"):
        again = opt2d3(tmp_path, p, "-i", out, "-t", "DOSS", "-o", "props")
        assert again.returncode == 0, again.stdout + again.stderr
        assert "Inputs:" not in again.stdout, again.stdout
    assert files(p / "props") == [RECORD, RECORD + ".lock", "NiO_B_doss.d3", "NiO_B_doss.f9", "NiO_B_doss.handoff",
                                  "NiO_doss.d3", "NiO_doss.f9", "NiO_doss.handoff"]


def test_opt_and_sp_of_one_folder_are_written_as_before(tmp_path):
    p = tmp_path / "p"
    scf(p / "A", "NiO_opt.out", "OPT")
    scf(p / "A", "NiO_sp.out", "SP")
    for out in ("A/NiO_opt.out", "A/NiO_sp.out"):
        proc = opt2d3(tmp_path, p, "-i", out, "-t", "DOSS", "-o", "props")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "Inputs:" not in proc.stdout and "is written as" not in proc.stdout, proc.stdout
    assert files(p / "props") == [RECORD, RECORD + ".lock", "NiO_opt_doss.d3", "NiO_opt_doss.f9",
                                  "NiO_opt_doss.handoff", "NiO_sp_doss.d3", "NiO_sp_doss.f9", "NiO_sp_doss.handoff"]


def test_two_outputs_whose_decks_take_one_base_are_named_apart(tmp_path):
    p = tmp_path / "p"
    scf(p / "A", "NiO_sp.out", "SP")
    scf(p / "B", "NiO.out", "OPT")
    for out in ("A/NiO_sp.out", "B/NiO.out"):
        proc = opt2d3(tmp_path, p, "-i", out, "-t", "DOSS", "-o", "props")
        assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [f for f in files(p / "props") if f.endswith(".d3")] == ["NiO_B_doss.d3", "NiO_doss.d3"]


def test_an_output_named_apart_still_finds_its_wavefunction_by_its_own_name(tmp_path):
    p = tmp_path / "p"
    scf(p / "A", "NiO_sp.out", "SP")
    scf(p / "B", "NiO_sp.out", "OPT", wavefunction=False)
    (p / "B" / "NiO.f9").write_text("B's wavefunction\n")      # named by the base, as opt2d3 looks for it
    assert opt2d3(tmp_path, p, "-i", "A/NiO_sp.out", "-t", "DOSS", "-o", "props").returncode == 0
    proc = opt2d3(tmp_path, p, "-i", "B/NiO_sp.out", "-t", "DOSS", "-o", "props")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (p / "props" / "NiO_B_doss.f9").read_text() == "B's wavefunction\n"


def test_a_name_given_with_name(tmp_path):
    p = two_folders(tmp_path)
    proc = opt2d3(tmp_path, p, "-i", "B/NiO_sp.out", "-t", "DOSS", "-o", "props", "--name", "B/NiO_sp.out=NiO_hp")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [f for f in files(p / "props") if not f.startswith(".")] == ["NiO_hp_doss.d3", "NiO_hp_doss.f9",
                                                                       "NiO_hp_doss.handoff"]


def test_dry_run_shows_the_names_and_writes_nothing(tmp_path):
    p = two_folders(tmp_path)
    assert opt2d3(tmp_path, p, "-i", "A/NiO_sp.out", "-t", "DOSS", "-o", "props").returncode == 0
    before = {x.relative_to(p / "props").as_posix(): sha(x) for x in (p / "props").rglob("*") if x.is_file()}
    proc = opt2d3(tmp_path, p, "-i", "B/NiO_sp.out", "-t", "DOSS", "-o", "props", "--dry-run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Inputs: 1 file." in proc.stdout.splitlines(), proc.stdout
    assert any(ln.strip() == "Would write: props/NiO_B_doss.d3" for ln in proc.stdout.splitlines()), proc.stdout
    assert {x.relative_to(p / "props").as_posix(): sha(x) for x in (p / "props").rglob("*") if x.is_file()} == before


# ---------------------------------------------------------------------------------------------- row 4

def newk(path):
    """The NEWK mesh line of a DOSS deck (the parent's SHRINK: 12 24 is the one the output prints)."""
    lines = path.read_text().splitlines()
    assert lines[0] == "NEWK"
    return lines[1]


def test_a_neighbor_deck_whose_name_only_starts_the_same_is_not_taken(tmp_path):
    d = tmp_path / "d"
    scf(d, "NiO.out", own_deck=False)
    deck(d / "NiO2.d12", shrink=16)
    band = opt2d3(tmp_path, d, "-i", "NiO.out", "-t", "BAND", "-o", "band")
    assert band.returncode == 0, band.stdout + band.stderr
    assert "from original D12 file" not in band.stdout, band.stdout
    doss = opt2d3(tmp_path, d, "-i", "NiO.out", "-t", "DOSS", "-o", "doss")
    assert doss.returncode == 0, doss.stdout + doss.stderr
    assert newk(d / "doss" / "NiO_doss.d3") == "12 24"


def test_the_outputs_own_deck_with_a_calculation_word_is_taken(tmp_path):
    d = tmp_path / "d"
    scf(d, "NiO.out", own_deck=False)
    deck(d / "NiO_opt.d12", shrink=10)
    proc = opt2d3(tmp_path, d, "-i", "NiO.out", "-t", "DOSS", "-o", "doss")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert newk(d / "doss" / "NiO_doss.d3") == "10 20"


def test_two_decks_of_the_run_beside_it_stop_the_run(tmp_path):
    d = tmp_path / "d"
    scf(d, "NiO.out", own_deck=False)
    deck(d / "NiO_opt.d12", shrink=10)
    deck(d / "NiO_sp.d12", shrink=14)
    proc = opt2d3(tmp_path, d, "-i", "NiO.out", "-t", "DOSS", "-o", "doss")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert ("mace opt2d3: NiO: 2 decks of this run are beside it (NiO_opt.d12, NiO_sp.d12); none is taken. "
            "Copy the one to use to NiO.d12.") in proc.stderr.splitlines(), proc.stderr
    assert not list(d.rglob("*.d3"))


def test_the_first_token_of_a_stem_does_not_choose_a_deck(tmp_path):
    d = tmp_path / "d"
    scf(d, "1_dia_sp.out", own_deck=False)
    deck(d / "1_other.d12", shrink=16)
    doss = opt2d3(tmp_path, d, "-i", "1_dia_sp.out", "-t", "DOSS", "-o", "doss")
    assert doss.returncode == 0, doss.stdout + doss.stderr
    assert newk(d / "doss" / "1_dia_doss.d3") == "12 24"
    band = opt2d3(tmp_path, d, "-i", "1_dia_sp.out", "-t", "BAND", "-o", "band")
    assert band.returncode == 0 and "from original D12 file" not in band.stdout, band.stdout + band.stderr


# ---------------------------------------------------------------------------------------------- row 5

FORT9_NOTE = ("Note: fort.9 is beside NiO_sp.out and 1 other output, so MACE cannot tell which run wrote it: copy it "
              "to NiO_sp.f9 to use it.")


def test_a_bare_fort9_beside_two_outputs_is_not_taken(tmp_path):
    d = tmp_path / "d"
    scf(d, "NiO_sp.out", wavefunction=False)
    scf(d, "Other_sp.out", "OPT", wavefunction=False)
    (d / "fort.9").write_text("fort9 placeholder\n")
    proc = opt2d3(tmp_path, d, "-i", "NiO_sp.out", "-t", "BAND", "-o", "out")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert any(ln.endswith(FORT9_NOTE) for ln in proc.stdout.splitlines()), proc.stdout
    assert "mace opt2d3: no wavefunction (NiO_sp.f9) beside the output: no deck written" in proc.stderr
    assert "Copying wavefunction" not in proc.stdout
    assert not list(d.rglob("*.d3")) and not (d / "out" / "NiO_band.f9").exists()


def test_a_bare_fort9_beside_one_output_is_taken(tmp_path):
    d = tmp_path / "d"
    scf(d, "NiO_sp.out", wavefunction=False)
    (d / "slurm-12345.out").write_text("a job's log\n")
    (d / "fort.9").write_text("fort9 placeholder\n")
    proc = opt2d3(tmp_path, d, "-i", "NiO_sp.out", "-t", "BAND", "-o", "out")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any(ln.endswith("Copying wavefunction: fort.9 -> NiO_band.f9") for ln in proc.stdout.splitlines())
    assert "cannot tell which run wrote it" not in proc.stdout


# ---------------------------------------------------------------------------------------------- S-56

def test_names_that_differ_only_in_case_are_one_name(tmp_path):
    # 1.1.6 wrote props/nio_doss.d3 and props/NiO_doss.d3: one file on a file system that ignores case
    p = tmp_path / "p"
    scf(p / "A", "nio_sp.out", "SP")
    scf(p / "B", "NiO_sp.out", "OPT")
    for out in ("A/nio_sp.out", "B/NiO_sp.out"):
        proc = opt2d3(tmp_path, p, "-i", out, "-t", "DOSS", "-o", "props")
        assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [f for f in files(p / "props") if f.endswith(".d3")] == ["NiO_B_doss.d3", "nio_doss.d3"]
