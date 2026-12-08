"""`mace convert` (CRYSTAL) reads each CIF's dimensionality from its vacuum, as `--code qe` and `--code lammps` do
(U-336, U-035; Upgrading sentence S-39).

Before: every CIF became a 3D CRYSTAL deck unless the dimensionality question was answered on the custom path: the
defaults screen said "Dimensionality: 3D (bulk): CRYSTAL", the question's default was 1, and the options file kept
"dimensionality": "CRYSTAL" for every later --batch run.

Now: at least 5 Å of empty space between atom surfaces along a lattice vector makes it non-periodic
(`mace.codes.cli.detected_pbc`, the other codes' rule). Each file of a folder is converted as detected on the Enter
path and with --batch when the options leave the dimensionality out, with one `Note:` line per file that is not 3D;
the defaults screen and the summary say the detected kind ("2D (slab) (detected): SLAB"), a folder of several kinds
"detected per file"; the question's default is the detected kind and, for a folder of several kinds, a fifth entry
"5. Detect per file". A
detected value is never saved; a typed one is (the question's answer, --dimensionality, an options file's value),
and it wins over detection: the flag over the file over detection. A cell CRYSTAL's writer cannot take as it is
(not at right angles, or its vacuum not along c, a chain not along a) is turned first for a detected kind or the
flag, with every distance kept (`mace.codes.crystal.orient`, GUI Setup's function); a cell it takes as it is goes
through unchanged, so its deck is the deck the same kind typed gives.

Every conversion is `mace_cli convert` as a subprocess on the example suite's CIFs (hBN, polyacetylene, EC, diamond)
or on small structures built here. Expected distances come from the CIF the test wrote, never from the code under
test; the 3D decks `--dimensionality 3` must reproduce were cut from the Enter path of the release before this one.
"""
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest

from helpers import CORPUS, REPO_ROOT, mace_env, run_mace

ase = pytest.importorskip("ase")
pytest.importorskip("spglib")

SUITE = REPO_ROOT / "examples" / "suite"
HBN = SUITE / "3-slab-2d/hBN/structure/hBN.cif"
PA = SUITE / "4-polymer-1d/polyacetylene/structure/polyacetylene.cif"
EC = SUITE / "5-molecule-0d/EC/OPT/EC_opt.cif"
DIAMOND = SUITE / "2-dense-3d/diamond/OPT/diamond_opt.cif"
ENTER = "\n" * 300
CUSTOM = "n\n\n"            # no to the defaults, Enter at the symmetry settings; the next answer is the dimensionality
QUESTION = "Select system dimensionality"
HBN_NOTE = "Note: hBN.cif has 18.3 Å of vacuum along c: written as a 2D slab (--dimensionality 3 writes a 3D crystal)."
TURN = re.compile(r"Note: (?P<name>\S+) has (?:at least )?[\d.]+ Å of vacuum along (?P<axes>[abc, and]+): "
                  r"(?P<turn>turned so the vacuum is along c|turned so the chain is along a|moved into a cubic box) "
                  r"\(every distance kept\) and written as a (?P<kind>2D slab|1D polymer|0D molecule) "
                  r"\(--dimensionality 3 writes a 3D crystal\)\.")
# the Enter-path deck of the suite's hBN before this change (a 3D deck): --dimensionality 3 writes it byte for byte
HBN_3D_DECK = """hBN_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2
CRYSTAL
0 0 0
187
2.50400000 20.00000000
2
5 0.3333333333 0.6666666667 0.0000000000 Biso 1.000000 B
7 0.6666666667 0.3333333333 0.0000000000 Biso 1.000000 N
OPTGEOM
FULLOPTG
MAXCYCLE
800
TOLDEG
0.0003
TOLDEX
0.0012
TOLDEE
7
ENDOPT
BASISSET
POB-TZVP-REV2
DFT
SPIN
HSE06-D3
XLGRID
ENDDFT
TOLINTEG
7 7 7 7 14
TOLDEE
7
SHRINK
12 24
SCFDIR
MAXCYCLE
800
FMIXING
30
DIIS
HISTDIIS
100
PPAN
END
"""
# the same for a corpus molecule box (73 lines): its sha256
CORPUS_MOLECULE = "CIFs/1LiFSI-1DEC-conf1_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized.cif"
CORPUS_MOLECULE_3D = "c5d7dfd473129c0dd7e32b7ecef0170081916f0e4de3bae9b32010404061f2a8"


# ---------------------------------------------------------------- structures built here

def _cif_text(atoms):
    from ase.io import write
    buf = io.BytesIO()
    write(buf, atoms, format="cif")
    return buf.getvalue().decode()


def water_triclinic():
    """A water molecule in the middle of a triclinic 15 Å box (alpha 80°, beta 95°, gamma 105°)."""
    from ase import Atoms
    from ase.geometry import cellpar_to_cell
    cell = cellpar_to_cell([15.0, 15.0, 15.0, 80, 95, 105])
    pos = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.927, 0.0]]) + cell.sum(0) / 2
    return Atoms("OH2", positions=pos, cell=cell, pbc=True)


def graphene_vacuum_along_a():
    """A rectangular graphene layer in the b-c plane of an orthogonal cell, 20 Å along a (its vacuum)."""
    from ase import Atoms
    b, c = 2.46, 2.46 * 3 ** 0.5
    frac = [[0.5, 0.0, 0.0], [0.5, 0.5, 1 / 6], [0.5, 0.5, 0.5], [0.5, 0.0, 2 / 3]]
    return Atoms("C4", scaled_positions=frac, cell=np.diag([20.0, b, c]), pbc=True)


def diagonal_layer():
    """Carbon atoms on the plane x = y of a 10 Å cube: the vacuum between the planes runs along a diagonal, so no
    lattice vector has 5 Å of vacuum across it."""
    from ase import Atoms
    pos = [[t, t, z] for t in np.arange(0.0, 10.0, 1.25) for z in np.arange(0.0, 10.0, 1.25)]
    return Atoms("C%d" % len(pos), positions=pos, cell=np.eye(3) * 10.0, pbc=True)


# ---------------------------------------------------------------- running and reading

def convert(tmp_path, name, cifs, *flags, stdin=ENTER, options=None):
    """``mace convert`` in a new folder holding ``cifs`` ({file name: text or path}); with ``options`` (a dict) as
    --batch with that options file. Returns (process, stdout + stderr, {deck name: text}, folder)."""
    folder = tmp_path / name
    folder.mkdir()
    for fname, src in cifs.items():
        (folder / fname).write_text(src.read_text(encoding="utf-8") if isinstance(src, Path) else src,
                                    encoding="utf-8")
    args = ["convert", "--cif-dir", "."]
    if options is not None:
        (folder / "options.json").write_text(json.dumps(options), encoding="utf-8")
        args += ["--batch", "--options-file", "options.json"]
        stdin = None
    proc = run_mace(*args, *flags, cwd=folder, env=mace_env(tmp_path / f"env-{name}", MACE_FOLDER_SETTINGS="none"),
                    stdin=stdin)
    decks = {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.d12"))}
    return proc, proc.stdout + proc.stderr, decks, folder


def saved(folder):
    return json.loads((folder / "cif2d12_options.json").read_text(encoding="utf-8"))


def first_keyword(deck):
    return deck.splitlines()[1]


def _pairs(xyz, images):
    """Sorted distances under 3 Å between every atom and every image of every other (and of itself, off 0)."""
    out = []
    for i in range(len(xyz)):
        for j in range(len(xyz)):
            for t in images:
                if i == j and not np.any(t):
                    continue
                d = float(np.linalg.norm(xyz[j] + t - xyz[i]))
                if d < 3.0:
                    out.append(d)
    return sorted(out)


def cif_distances(atoms):
    cell = atoms.cell.array
    images = [np.array([i, j, k]) @ cell for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    return _pairs(atoms.positions, images)


def deck_distances(deck):
    """The distances under 3 Å of a SLAB (layer group 1) or MOLECULE (point group 1) deck's atoms, as CRYSTAL reads
    the geometry block: a slab's x and y fractional on the a, b, gamma it gives and z in Å; a molecule's x, y and z
    in Å."""
    lines = deck.splitlines()
    kind = lines[1]
    assert lines[2] == "1", "a deck in group 1 lists every atom"
    if kind == "MOLECULE":
        n = int(lines[3])
        xyz = np.array([[float(v) for v in ln.split()[1:4]] for ln in lines[4:4 + n]])
        return _pairs(xyz, [np.zeros(3)])
    assert kind == "SLAB"
    a, b, gamma = (float(v) for v in lines[3].split())
    g = np.radians(gamma)
    A, B = np.array([a, 0.0, 0.0]), np.array([b * np.cos(g), b * np.sin(g), 0.0])
    n = int(lines[4])
    rows = [[float(v) for v in ln.split()[1:4]] for ln in lines[5:5 + n]]
    xyz = np.array([fx * A + fy * B + np.array([0.0, 0.0, z]) for fx, fy, z in rows])
    return _pairs(xyz, [i * A + j * B for i in (-1, 0, 1) for j in (-1, 0, 1)])


def assert_same_distances(deck, atoms):
    got, want = deck_distances(deck), cif_distances(atoms)
    assert len(got) == len(want) and len(want) > 0, (got, want)
    assert max(abs(x - y) for x, y in zip(got, want)) < 1e-4, (got, want)


# ---------------------------------------------------------------- row 2: the detection

def test_detected_kind_reads_the_suite_as_the_other_codes_do(tmp_path):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    expect = {HBN: ("SLAB", ["c"]), PA: ("POLYMER", ["b", "c"]), EC: ("MOLECULE", ["a", "b", "c"]),
              DIAMOND: ("CRYSTAL", [])}
    for path, (kind, axes) in expect.items():
        got = C.detected_kind(str(path))
        assert (got[0], got[2]) == (kind, axes), (path.name, got)
        # the number of periodic directions --code qe marks as detected for the same file
        folder = tmp_path / ("qe-" + path.stem)
        folder.mkdir()
        (folder / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        proc = run_mace("convert", "--code", "qe", path.name, cwd=folder,
                        env=mace_env(tmp_path / ("env-qe-" + path.stem), MACE_FOLDER_SETTINGS="none"), stdin="")
        found = re.search(r"(\d)D \(\w+\) \(detected\)", proc.stdout + proc.stderr)
        assert found and int(found.group(1)) == 3 - len(axes), (path.name, proc.stdout[-2000:])
    assert C.detected_kind(str(HBN))[1][2] == pytest.approx(18.32, abs=0.01)


# ---------------------------------------------------------------- row 3: the turned cell

def test_a_water_molecule_in_a_triclinic_box_is_turned_and_keeps_every_distance(tmp_path):
    water = water_triclinic()
    proc, out, decks, _ = convert(tmp_path, "water", {"water.cif": _cif_text(water)}, "--low-dim-symmetry", "none")
    assert proc.returncode == 0 and list(decks) == ["water_MOLECULE_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"], out
    note = TURN.search(out)
    assert note and note.group("name") == "water.cif" and note.group("turn") == "moved into a cubic box", out
    assert note.group("axes") == "a, b and c" and note.group("kind") == "0D molecule"
    assert_same_distances(next(iter(decks.values())), water)


def test_a_slab_with_its_vacuum_along_a_is_turned_and_keeps_every_distance(tmp_path):
    layer = graphene_vacuum_along_a()
    proc, out, decks, _ = convert(tmp_path, "graphene", {"graphene_a.cif": _cif_text(layer)})
    assert proc.returncode == 0 and list(decks) == ["graphene_a_SLAB_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"], out
    note = TURN.search(out)
    assert note and note.group("turn") == "turned so the vacuum is along c" and note.group("axes") == "a", out
    assert_same_distances(next(iter(decks.values())), layer)


@pytest.mark.parametrize("cif, kind", [(HBN, "SLAB"), (PA, "POLYMER"), (EC, "MOLECULE")],
                         ids=["hBN", "polyacetylene", "EC"])
def test_a_cell_the_writer_takes_is_written_as_the_typed_kind_writes_it(tmp_path, cif, kind):
    proc, out, decks, folder = convert(tmp_path, "enter", {cif.name: cif})
    assert proc.returncode == 0 and len(decks) == 1, out
    assert "turned" not in out and "moved into" not in out
    typed = dict(saved(folder), dimensionality=kind)
    proc2, out2, decks2, _ = convert(tmp_path, "typed", {cif.name: cif}, options=typed)
    assert proc2.returncode == 0 and decks2 == decks, out2
    assert f"_{kind}_" in next(iter(decks))


def test_vacuum_along_a_diagonal_is_no_vacuum_along_a_cell_vector_and_stays_3d(tmp_path):
    proc, out, decks, _ = convert(tmp_path, "diag", {"diagonal.cif": _cif_text(diagonal_layer())})
    assert proc.returncode == 0 and len(decks) == 1, out
    assert first_keyword(next(iter(decks.values()))) == "CRYSTAL"
    assert "Note: diagonal.cif" not in out


def test_a_detected_kind_the_orienter_refuses_falls_back_to_3d_with_a_note(tmp_path, monkeypatch, capsys):
    from mace.codes.crystal import orient
    from mace.codes.crystal.d12 import NewCifToD12 as C
    from mace.codes.crystal.d12.d12_config import config_to_cif_options

    def refuse(*args, **kwargs):
        raise orient.OrientError("MACE cannot orient this cell for a SLAB deck: the vacuum is not along one cell "
                                 "vector.")
    # mace.gui.structures re-exports the name: imported before the patch and patched with it, so neither module
    # keeps the refusing orienter after this test (a first import inside the patch bound it for good)
    from mace.gui import structures
    monkeypatch.setattr(orient, "standardize_for_dim", refuse)
    monkeypatch.setattr(structures, "standardize_for_dim", refuse)
    folder = tmp_path / "cifs"
    folder.mkdir()
    (folder / "graphene_a.cif").write_text(_cif_text(graphene_vacuum_along_a()), encoding="utf-8")
    options = config_to_cif_options({"calculation_type": "SP", "method": "DFT", "functional": "PBE",
                                     "basis_set": "POB-TZVP-REV2", "basis_set_type": "INTERNAL"})
    assert "dimensionality" not in options
    written, found = C.process_cifs(str(folder), options, str(tmp_path / "out"), interactive=False)
    out = capsys.readouterr()
    assert (written, found) == (1, 1)
    assert ("Note: graphene_a.cif: MACE cannot orient this cell for a SLAB deck: the vacuum is not along one cell "
            "vector; converted as 3D (--dimensionality 2 after reorienting the cell).") in out.out + out.err
    assert [p.name for p in (tmp_path / "out").glob("*.d12")] == ["graphene_a_CRYSTAL_SP_symm_PBE_POB-TZVP-REV2.d12"]


# ---------------------------------------------------------------- row 4: the screen and the Enter path

@pytest.mark.parametrize("cif, line", [(HBN, "Dimensionality: 2D (slab) (detected): SLAB"),
                                       (DIAMOND, "Dimensionality: 3D (bulk) (detected): CRYSTAL")],
                         ids=["hBN", "diamond"])
def test_the_defaults_screen_says_the_detected_kind(tmp_path, cif, line):
    proc, out, decks, folder = convert(tmp_path, "one", {cif.name: cif})
    assert proc.returncode == 0, out
    screen = out.split("Do you want to use these default settings?")[0]
    assert line in screen.splitlines(), screen[-1500:]
    assert out.count(line) == 2            # the screen and the summary
    assert (HBN_NOTE in out) == (cif == HBN)
    assert "dimensionality" not in saved(folder)


def test_a_folder_of_two_kinds_is_converted_file_by_file(tmp_path):
    cifs = {"hBN.cif": HBN, "diamond_opt.cif": DIAMOND}
    proc, out, decks, folder = convert(tmp_path, "mixed", cifs)
    assert proc.returncode == 0, out
    lines = out.splitlines()
    assert "Dimensionality: detected per file" in out.split("Do you want to use these default settings?")[0]
    summary = lines.index("--- Selected Options Summary ---")
    first = next(i for i, ln in enumerate(lines) if ln.startswith("Processing "))
    assert "hBN.cif: 2D (slab), 18.3 Å of vacuum along c" in lines[summary:first]
    assert not any(ln.startswith("diamond_opt.cif:") for ln in lines[summary:first])
    assert HBN_NOTE in out and "Note: diamond_opt.cif" not in out
    assert sorted(decks) == ["diamond_opt_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12",
                             "hBN_SLAB_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"]
    assert [first_keyword(decks[n]) for n in sorted(decks)] == ["CRYSTAL", "SLAB"]
    options = saved(folder)
    assert "dimensionality" not in options
    # --batch with an options file that leaves the dimensionality out: the same decks
    proc2, out2, decks2, _ = convert(tmp_path, "mixed-batch", cifs, options=options)
    assert proc2.returncode == 0 and decks2 == decks, out2
    assert "Dimensionality: detected per file" in out2 and HBN_NOTE in out2


def test_explain_defaults_says_the_rule(tmp_path):
    folder = tmp_path / "explain"
    folder.mkdir()
    proc = run_mace("convert", "--explain-defaults", cwd=folder,
                    env=mace_env(tmp_path / "env-explain", MACE_FOLDER_SETTINGS="none"), stdin="")
    assert proc.returncode == 0
    assert "Dimensionality: detected from each CIF's vacuum" in proc.stdout.splitlines()


# ---------------------------------------------------------------- row 5: the question and what is saved

def test_the_question_offers_the_detected_kind_and_its_answer_is_saved(tmp_path):
    proc, out, decks, folder = convert(tmp_path, "ask-enter", {"hBN.cif": HBN}, stdin=CUSTOM + ENTER)
    assert proc.returncode == 0, out
    block = out.split("Select system dimensionality:")[1].split("Select calculation type")[0]
    assert block.splitlines()[1:5] == ["1. 3D (bulk): CRYSTAL", "2. 2D (slab): SLAB",
                                       "3. 1D (polymer): POLYMER", "4. 0D (molecule): MOLECULE"]
    assert "Select system dimensionality (default: 2): " in out
    assert list(decks) == ["hBN_SLAB_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"]
    assert saved(folder)["dimensionality"] == "SLAB"          # an answer is typed, Enter too
    assert HBN_NOTE not in out
    proc, out, decks, folder = convert(tmp_path, "ask-1", {"hBN.cif": HBN}, stdin=CUSTOM + "1\n" + ENTER)
    assert proc.returncode == 0 and list(decks) == ["hBN_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"], out
    assert saved(folder)["dimensionality"] == "CRYSTAL"


def test_the_enter_paths_saved_file_detects_again_and_a_saved_value_wins(tmp_path):
    proc, out, _, folder = convert(tmp_path, "enter-hbn", {"hBN.cif": HBN})
    options = saved(folder)
    assert proc.returncode == 0 and "dimensionality" not in options, out
    proc, out, decks, _ = convert(tmp_path, "other-folder", {"diamond_opt.cif": DIAMOND, "EC_opt.cif": EC},
                                  options=options)
    assert proc.returncode == 0, out
    assert sorted(decks) == ["EC_opt_MOLECULE_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12",
                             "diamond_opt_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"]
    # a file that names the dimensionality (1.1.6 saved "CRYSTAL" in every one) keeps writing it, without a note
    proc, out, decks, _ = convert(tmp_path, "saved-3d", {"hBN.cif": HBN},
                                  options=dict(options, dimensionality="CRYSTAL"))
    assert proc.returncode == 0 and list(decks) == ["hBN_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"], out
    assert "Note: hBN.cif" not in out
    assert "Dimensionality: 3D (bulk): CRYSTAL" in out.splitlines()


def test_a_folder_of_several_kinds_gets_a_fifth_entry_detect_per_file(tmp_path):
    cifs = {"hBN.cif": HBN, "diamond_opt.cif": DIAMOND}
    proc, out, decks, folder = convert(tmp_path, "ask-mixed", cifs, stdin=CUSTOM + ENTER)
    assert proc.returncode == 0, out
    block = out.split("Select system dimensionality:")[1].split("Select calculation type")[0]
    assert block.splitlines()[1:6] == ["1. 3D (bulk): CRYSTAL", "2. 2D (slab): SLAB", "3. 1D (polymer): POLYMER",
                                       "4. 0D (molecule): MOLECULE", "5. Detect per file"]
    assert "Select system dimensionality (default: 5): " in out
    assert sorted(decks) == ["diamond_opt_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12",
                             "hBN_SLAB_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"]
    assert "dimensionality" not in saved(folder)
    # entries 1 to 4 keep their numbers and force one kind on every file
    proc, out, decks, folder = convert(tmp_path, "ask-mixed-1", cifs, stdin=CUSTOM + "1\n" + ENTER)
    assert proc.returncode == 0, out
    assert sorted(decks) == ["diamond_opt_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12",
                             "hBN_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"]
    assert saved(folder)["dimensionality"] == "CRYSTAL"


def test_a_folder_of_one_kind_keeps_four_entries(tmp_path):
    proc, out, _, _ = convert(tmp_path, "ask-two-slabs", {"hBN.cif": HBN, "graphene_a.cif":
                                                         _cif_text(graphene_vacuum_along_a())}, stdin=CUSTOM + ENTER)
    assert proc.returncode == 0, out
    assert "5. Detect per file" not in out and "Select system dimensionality (default: 2): " in out
    assert "Dimensionality: 2D (slab) (detected): SLAB" in out.splitlines()


# ---------------------------------------------------------------- row 6: the flag

def test_dimensionality_3_writes_the_3d_deck_of_before(tmp_path):
    proc, out, decks, folder = convert(tmp_path, "flag3", {"hBN.cif": HBN}, "--dimensionality", "3")
    assert proc.returncode == 0 and decks == {"hBN_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12": HBN_3D_DECK}, out
    assert "Note: hBN.cif" not in out and "Dimensionality: 3D (bulk): CRYSTAL" in out.splitlines()
    assert saved(folder)["dimensionality"] == "CRYSTAL"             # a given value is saved


def test_dimensionality_3_writes_the_3d_deck_of_before_for_a_corpus_molecule(tmp_path):
    src = CORPUS / CORPUS_MOLECULE
    if not src.is_file():
        pytest.skip("test/ corpus not present (gitignored)")
    proc, out, decks, _ = convert(tmp_path, "flag3-mol", {src.name: src}, "--dimensionality", "3")
    assert proc.returncode == 0 and len(decks) == 1, out
    name, text = next(iter(decks.items()))
    assert "_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized_CRYSTAL_OPT_" in name
    assert hashlib.sha256(text.encode()).hexdigest() == CORPUS_MOLECULE_3D


def test_dimensionality_2_turns_a_slab_whose_vacuum_is_along_a(tmp_path):
    layer = graphene_vacuum_along_a()
    proc, out, decks, folder = convert(tmp_path, "flag2", {"graphene_a.cif": _cif_text(layer)},
                                       "--dimensionality", "2", stdin=CUSTOM + ENTER)
    assert proc.returncode == 0 and len(decks) == 1, out
    assert QUESTION not in out                                     # given: not asked
    assert ("Note: graphene_a.cif: turned so the vacuum is along c (every distance kept) for its 2D slab deck."
            in out.splitlines())
    assert_same_distances(next(iter(decks.values())), layer)
    assert saved(folder)["dimensionality"] == "SLAB"


def test_the_flag_wins_over_the_options_file(tmp_path):
    proc, out, _, folder = convert(tmp_path, "enter", {"hBN.cif": HBN})
    options = dict(saved(folder), dimensionality="CRYSTAL")
    proc, out, decks, _ = convert(tmp_path, "flag-over-file", {"hBN.cif": HBN}, "--dimensionality", "2",
                                  options=options)
    assert proc.returncode == 0 and list(decks) == ["hBN_SLAB_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"], out
    assert "Note: hBN.cif" not in out


def test_the_flag_is_in_the_help(tmp_path):
    proc = run_mace("convert", "--help", cwd=tmp_path, env=mace_env(tmp_path / "env-help"), stdin=None)
    assert proc.returncode == 0
    text = " ".join(proc.stdout.split())
    assert ("--dimensionality {0,1,2,3} periodic dimensions of the structure (default: detected from its vacuum)"
            in text), proc.stdout


# ---------------------------------------------------------------- a carried kind is never detected

def test_a_carried_kind_is_written_whatever_the_vacuum(tmp_path, capsys):
    """process_cifs with the dimensionality in its options (as handoff_in passes another code's run's own) writes
    that kind: a slab with 3 Å of vacuum (3D by the 5 Å rule) is still a SLAB deck, and no line says detected."""
    from ase import Atoms
    from mace.codes.crystal.d12 import NewCifToD12 as C
    from mace.codes.crystal.d12.d12_config import config_to_cif_options
    b, c = 2.46, 2.46 * 3 ** 0.5
    thin = Atoms("C4", scaled_positions=[[0.0, 0.0, 0.5], [0.5, 1 / 6, 0.5], [0.5, 0.5, 0.5], [0.0, 2 / 3, 0.5]],
                 cell=np.diag([b, c, 4.5]), pbc=True)
    folder = tmp_path / "cifs"
    folder.mkdir()
    (folder / "thin.cif").write_text(_cif_text(thin), encoding="utf-8")
    options = config_to_cif_options({"calculation_type": "SP", "method": "DFT", "functional": "PBE",
                                     "basis_set": "POB-TZVP-REV2", "basis_set_type": "INTERNAL",
                                     "dimensionality": "SLAB"})
    assert C.process_cifs(str(folder), options, str(tmp_path / "out"), interactive=False) == (1, 1)
    out = capsys.readouterr()
    assert [p.name for p in (tmp_path / "out").glob("*.d12")] == ["thin_SLAB_SP_symm_PBE_POB-TZVP-REV2.d12"]
    assert "vacuum" not in out.out + out.err


def test_a_quantum_espresso_slab_runs_crystal_follow_up_is_a_slab(tmp_path):
    """mace next from a Quantum ESPRESSO slab run with --code crystal --batch carries the run's periodicity
    (handoff_in passes it, so the CRYSTAL deck is a SLAB whatever its vacuum), with the questions (NX) or without."""
    import lzma
    import shutil
    from test_cli_code_qe import child_env, mace
    run = SUITE / "qe/3-slab-2d/hBN/SP"
    stem = "hBN_dft_qe_sp_HSE06-D3_pdnc04"
    for flags, stdin in ((("--batch",), ""), ((), "\n" * 60)):
        work = tmp_path / ("batch" if flags else "asked")
        work.mkdir()
        (work / (stem + ".pwo")).write_bytes(lzma.decompress((run / (stem + ".pwo.xz")).read_bytes()))
        for suffix in (".pwi", ".mace.json"):
            shutil.copyfile(run / (stem + suffix), work / (stem + suffix))
        p = mace(child_env(tmp_path), "next", "--code", "crystal", "--calc-type", "SP", *flags, stem + ".pwo",
                 cwd=work, stdin=stdin)
        assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
        (deck,) = work.glob("*.d12")
        lines = deck.read_text().splitlines()
        assert lines[1] == "SLAB", lines[:4]
