"""`mace convert --cif-dir` (CRYSTAL): two CIFs never share a deck (NAMES-d2 row 1; N-03, N-04; Upgrading sentence
S-56's case clause).

Before: `NiO.cif` and `NiO.mcif` in one folder both wrote `NiO_CRYSTAL_SP_...d12`, the second over the first ("...
already exists; it is replaced by the new deck"), exit 0; `NiO.CIF` was not read ("No CIF files found", as in 1.1.6,
which read `*.cif` only on a file system that keeps case); `nio.cif` beside `NiO.cif` wrote `nio_...` and `NiO_...`,
one file where case is ignored. Now the deck's stem is the CIF's stem unless two CIFs of the folder share it without
case: those two are named apart (`NiO_cif`, `NiO_mcif`; names that differ only in case by the hash form) and the table
of names is printed first. An output folder the user names keeps a small record, `.mace_names.json`, of which CIF
wrote which deck (never beside the CIFs themselves, never in a folder MACE stages for itself), so a second run keeps
the names. `--name FILE=NAME` names a deck; `--preview` prints the decks the run would write and writes nothing.

Folders without repeated names keep their decks' names and bytes: `NiO_bulk.cif` and `NiO_slab.cif` never collided
and are not renamed (C2N-116).

Every run is `mace_cli convert --batch` as a subprocess with an options file of the Enter path (SP); the NiO CIF is
MAG-b's, the magnetic CIF `tests/data/mcif/NiO_afm_R-3m.mcif`.
"""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import child_env, mace
from test_mag_b_study import NIO_CIF
from test_mag_c_convert_cli import options  # noqa: F401  (the module fixture: the Enter path's options, SP)

MCIF = REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
RECORD = ".mace_names.json"
#: the tail every deck of these runs has after its stem: the dimensionality and the options of the Enter path (SP)
TAIL = "_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12"

pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the decks are written in their space group")


def _work(tmp_path, options, files, name="w"):
    """A work folder with the options file and ``cifs/`` holding ``files`` ({name: "NiO" or "mcif"})."""
    w = tmp_path / name
    (w / "cifs").mkdir(parents=True)
    for f, kind in files.items():
        if kind == "mcif":
            shutil.copyfile(MCIF, w / "cifs" / f)
        else:
            (w / "cifs" / f).write_text(NIO_CIF, encoding="utf-8")
    (w / "cif2d12_options.json").write_text(json.dumps(options, indent=2), encoding="utf-8")
    return w


def run(tmp_path, work, *flags):
    return mace(child_env(tmp_path), "convert", "--batch", "--cif-dir", "cifs", *flags, cwd=work, stdin=None)


def decks(folder):
    return sorted(p.name for p in Path(folder).iterdir() if p.name.endswith(".d12"))


def record(folder):
    path = Path(folder) / RECORD
    return json.loads(path.read_text(encoding="utf-8"))["names"] if path.exists() else None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_a_cif_and_a_magnetic_cif_of_one_name_write_two_decks(tmp_path, options):
    w = _work(tmp_path, options, {"NiO.cif": "NiO", "NiO.mcif": "mcif"})
    p = run(tmp_path, w, "--output-dir", "decks")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert decks(w / "decks") == ["NiO_cif" + TAIL, "NiO_mcif" + TAIL], p.stdout
    assert "already exists" not in p.stdout + p.stderr
    assert "Inputs: 2 files." in p.stdout
    assert "2 files are named NiO: each gets the rest of its file name" in p.stdout
    assert "ATOMSPIN" in (w / "decks" / ("NiO_mcif" + TAIL)).read_text()
    assert "ATOMSPIN" not in (w / "decks" / ("NiO_cif" + TAIL)).read_text()
    assert record(w / "decks") == {
        "NiO_cif" + TAIL: {"source": "../cifs/NiO.cif", "sha256": sha(w / "cifs" / "NiO.cif")},
        "NiO_mcif" + TAIL: {"source": "../cifs/NiO.mcif", "sha256": sha(w / "cifs" / "NiO.mcif")}}
    # a second run keeps the names: each deck is its own CIF's, replaced as before
    q = run(tmp_path, w, "--output-dir", "decks")
    assert q.returncode == 0, q.stdout[-3000:] + q.stderr[-3000:]
    assert decks(w / "decks") == ["NiO_cif" + TAIL, "NiO_mcif" + TAIL], q.stdout
    assert (q.stdout + q.stderr).count("already exists; it is replaced by the new deck") == 2, q.stdout
    # beside the CIFs: the two decks, and no record there
    r = run(tmp_path, w)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert decks(w / "cifs") == ["NiO_cif" + TAIL, "NiO_mcif" + TAIL], r.stdout
    assert record(w / "cifs") is None


def test_a_cif_with_a_capital_suffix_is_read(tmp_path, options):
    """1.1.6 read `*.cif` only: on a file system that keeps case `NiO.CIF` was not read there either."""
    w = _work(tmp_path, options, {"NiO.CIF": "NiO"})
    p = run(tmp_path, w)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "Found 1 CIF files to process" in p.stdout or "Found 1 CIF file to process" in p.stdout
    assert decks(w / "cifs") == ["NiO" + TAIL]
    assert "Inputs:" not in p.stdout


def test_names_that_differ_only_in_case_are_named_apart(tmp_path, options):
    """S-56: `nio.cif` and `NiO.cif` are one name; 1.1.6 wrote `nio_...` and `NiO_...`, one file where case is
    ignored. In one folder nothing but the case tells them apart: each takes the hash form."""
    w = _work(tmp_path, options, {"nio.cif": "NiO", "NiO.cif": "NiO"})
    p = run(tmp_path, w, "--output-dir", "decks")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    got = decks(w / "decks")
    assert len(got) == 2 and "nio" + TAIL not in got and "NiO" + TAIL not in got, got
    assert len({g.lower() for g in got}) == 2, got
    assert "Inputs: 2 files." in p.stdout
    assert sorted(v["source"] for v in record(w / "decks").values()) == ["../cifs/NiO.cif", "../cifs/nio.cif"]


def test_other_stems_keep_their_decks_and_bytes(tmp_path, options):
    """C2N-116: `NiO_bulk.cif` and `NiO_slab.cif` never collided: the decks of `$BASE` (names, bytes, lines), no
    table, beside the CIFs and in an output folder alike."""
    w = _work(tmp_path, options, {"NiO_bulk.cif": "NiO", "NiO_slab.cif": "NiO"})
    p = run(tmp_path, w)
    q = run(tmp_path, w, "--output-dir", "decks")
    for got in (p, q):
        assert got.returncode == 0, got.stdout[-3000:] + got.stderr[-3000:]
        assert "Inputs:" not in got.stdout and "Note:" not in got.stdout
        assert "Found 2 CIF files to process" in got.stdout
    assert decks(w / "cifs") == decks(w / "decks") == ["NiO_bulk" + TAIL, "NiO_slab" + TAIL]
    for d in decks(w / "decks"):
        assert (w / "cifs" / d).read_bytes() == (w / "decks" / d).read_bytes()
        assert "Created %s" % (Path("cifs") / d) in p.stdout and "Created %s" % (Path("decks") / d) in q.stdout
    # the bytes of $BASE: the two decks differ only in their title line
    a, b = ((w / "decks" / d).read_text().splitlines() for d in decks(w / "decks"))
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [0] and len(a) == len(b)
    assert sha(w / "decks" / ("NiO_bulk" + TAIL)) == PINNED["NiO_bulk"], sha(w / "decks" / ("NiO_bulk" + TAIL))


#: the sha256 of `NiO_bulk.cif`'s deck at `$BASE` (49079106c), measured on dev-amd20
PINNED = {"NiO_bulk": "a93e5cf96b132d42dbd7f4e169fdff4cd31b43da2c9023756676a281079845e6"}


def test_an_output_folder_records_which_cif_wrote_each_deck(tmp_path, options):
    """The record is kept only in an output folder the user names: never beside the CIFs."""
    w = _work(tmp_path, options, {"NiO_bulk.cif": "NiO", "NiO_slab.cif": "NiO"})
    p = run(tmp_path, w, "--output-dir", "decks")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert record(w / "decks") == {
        "NiO_bulk" + TAIL: {"source": "../cifs/NiO_bulk.cif", "sha256": sha(w / "cifs" / "NiO_bulk.cif")},
        "NiO_slab" + TAIL: {"source": "../cifs/NiO_slab.cif", "sha256": sha(w / "cifs" / "NiO_slab.cif")}}
    q = run(tmp_path, w)
    assert q.returncode == 0 and record(w / "cifs") is None


def test_a_deck_the_folder_holds_without_a_record(tmp_path, options):
    """Round 252 A: one CIF of that name replaces the deck (1.1.6's rule) and is recorded as its writer; two CIFs of
    that name are both named apart and the deck is kept."""
    w = _work(tmp_path, options, {"NiO.cif": "NiO"})
    (w / "decks").mkdir()
    (w / "decks" / ("NiO" + TAIL)).write_text("an older deck\n")
    p = run(tmp_path, w, "--output-dir", "decks")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "NiO%s already exists; it is replaced by the new deck" % TAIL in p.stderr
    assert decks(w / "decks") == ["NiO" + TAIL] and "CRYSTAL" in (w / "decks" / ("NiO" + TAIL)).read_text()
    assert record(w / "decks")["NiO" + TAIL]["source"] == "../cifs/NiO.cif"

    v = _work(tmp_path, options, {"NiO.cif": "NiO", "NiO.mcif": "mcif"}, name="v")
    (v / "decks").mkdir()
    (v / "decks" / ("NiO" + TAIL)).write_text("an older deck\n")
    q = run(tmp_path, v, "--output-dir", "decks")
    assert q.returncode == 0, q.stdout[-3000:] + q.stderr[-3000:]
    assert decks(v / "decks") == ["NiO" + TAIL, "NiO_cif" + TAIL, "NiO_mcif" + TAIL], q.stdout
    assert (v / "decks" / ("NiO" + TAIL)).read_text() == "an older deck\n"
    assert ("Note: %s exists and MACE has no record of what wrote it; cifs/NiO.cif is written as %s"
            % (Path("decks") / ("NiO" + TAIL), Path("decks") / ("NiO_cif" + TAIL))) in q.stdout


def test_name_and_preview(tmp_path, options):
    w = _work(tmp_path, options, {"NiO.cif": "NiO", "NiO_slab.cif": "NiO"})
    p = run(tmp_path, w, "--output-dir", "decks", "--preview")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert not (w / "decks").exists() and sorted(x.name for x in (w / "cifs").iterdir()) == ["NiO.cif",
                                                                                            "NiO_slab.cif"]
    assert "Would write: %s" % (Path("decks") / ("NiO" + TAIL)) in p.stdout
    assert "Would write: %s" % (Path("decks") / ("NiO_slab" + TAIL)) in p.stdout
    q = run(tmp_path, w, "--output-dir", "decks", "--name", "cifs/NiO_slab.cif=NiO_thin")
    assert q.returncode == 0, q.stdout[-3000:] + q.stderr[-3000:]
    assert decks(w / "decks") == ["NiO" + TAIL, "NiO_thin" + TAIL]
    assert "named by you" in q.stdout
    r = run(tmp_path, w, "--output-dir", "decks", "--name", "cifs/missing.cif=X")
    assert r.returncode == 2 and "mace convert: cifs/missing.cif is not one of the inputs" in r.stderr, r.stderr
