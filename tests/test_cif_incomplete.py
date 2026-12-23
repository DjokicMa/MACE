"""CIFs that are not whole, and what stops a folder of ``mace convert`` (``mace_cli`` as a subprocess, all codes, and the
readers of the GUI):

- a row of the atom list with too few values: the file is not read (it gave an input with the atoms that were left);
- a list cut between two rows: read, with one sentence that names what the file states and what its atoms give; silent
  on every CIF that leaves something out on purpose, and on every CIF of the repository;
- a cell parameter that is no number, missing, or a length of 0: refused (the CRYSTAL converter ended in a segmentation
  fault, or wrote an input), and the next files are written;
- a file refused only while its input is written does not stop a folder with a magnetic order;
- ``--magnetic-moment ni=2``: one reading for every code.
"""
import contextlib
import io
import re
import subprocess
import warnings

import pytest

from helpers import REPO_ROOT
import test_convert_unread_moment as U
from test_cif_replaced import cif
from test_convert_unread_moment import FM, _folders

pytest.importorskip("ase")
pytest.importorskip("spglib")

UNREAD = "a row of its atom list has too few values (5 columns)"
MAY = "some atoms may be missing from the file"
QE = ("--code", "qe", "--cif-dir", ".", "--batch")
LAMMPS = ("--code", "lammps", "--cif-dir", ".", "--batch")
ROUTES = pytest.mark.parametrize("route", [(), FM, QE, QE + FM, LAMMPS],
                                 ids=["crystal", "crystal-fm", "qe", "qe-fm", "lammps"])


def stated(name="NiO", formula=None, z=None, drop=0, edit=lambda s: s):
    """The P1 CIF of ``name`` with a formula and Z, its last ``drop`` atoms left out."""
    text = re.sub(r"_chemical_formula_sum[^\n]*\n|_cell_formula_units_Z[^\n]*\n", "", cif(name)).rstrip("\n")
    lines = text.split("\n")
    lines = lines[:len(lines) - drop]
    head = (["_chemical_formula_sum '%s'" % formula] if formula else []) + (
        ["_cell_formula_units_Z %s" % z] if z is not None else [])
    return edit("\n".join(lines[:1] + head + lines[1:]) + "\n")


def cut_row(text):
    lines = text.rstrip("\n").split("\n")
    return "\n".join(lines[:-5] + [" ".join(lines[-5].split()[:3])])


def short_row(text):
    lines = text.rstrip("\n").split("\n")
    return "\n".join(lines[:-5] + [" ".join(lines[-5].split()[:4])] + lines[-4:]) + "\n"


def convert(tmp_path, monkeypatch, files, *flags, **kw):
    """``test_convert_unread_moment.convert`` on ``{name: text}``."""
    monkeypatch.setattr(U, "cif", lambda stem: files[stem + ".cif"])
    return U.convert(tmp_path, list(files), *flags, **kw)


# --- incomplete files ---------------------------------------------------------------------------------------------

@ROUTES
@pytest.mark.parametrize("broken", [cut_row, short_row], ids=["cut", "middle"])
def test_an_incomplete_row_is_an_unreadable_file(tmp_path, monkeypatch, route, broken):
    status, said, written = convert(tmp_path, monkeypatch, {"a.cif": broken(cif("NiO")), "MnO.cif": cif("MnO")}, *route)
    assert status == (1 if "--code" in route else 0), said[-3000:]
    assert _folders(written) in (["MnO"], ["MnO/FM"]) and "a.cif: " in said and UNREAD in said


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_one_incomplete_file(tmp_path, monkeypatch, code):
    status, said, written = convert(tmp_path, monkeypatch, {"a.cif": cut_row(cif("NiO"))}, "--code", code, "a.cif",
                                    "--batch")
    assert (status, written) == (1, []) and "Error processing a.cif: " in said and UNREAD in said


@ROUTES
def test_a_list_cut_between_two_rows_is_said_once(tmp_path, monkeypatch, route):
    status, said, written = convert(tmp_path, monkeypatch, {"a.cif": stated("NiO", "Ni O", 4, drop=2)}, *route)
    assert status == 0 and len(written) == 1, said[-3000:]
    assert said.count(f"a.cif states 4 x (Ni O) in its cell, but its atoms give Ni4 O2: {MAY}. Check it before you "
                      "run.") == 1


@pytest.mark.parametrize("flags", [("--dimensionality", "0"), ("--atomspin", "Ni=1")], ids=["turned", "atomspin"])
def test_it_is_said_for_a_deck_written_from_another_file_too(tmp_path, monkeypatch, flags):
    _, said, _ = convert(tmp_path, monkeypatch, {"a.cif": stated("NiO", "Ni O", 4, drop=2)}, *flags)
    assert said.count(MAY) == 1, said[-3000:]


HNOTE = "a.cif states H8 but lists H4: hydrogen atoms are missing from the file; add them before you compute energies"


def _hydrogens(n, share=1):
    """``n`` hydrogen rows more in the atom list of NiO, each with the occupancy ``share``."""
    def edit(text):
        text = text.replace("_atom_site_fract_z\n", "_atom_site_fract_z\n_atom_site_occupancy\n")
        text = re.sub(r"(?m)^((Ni|O)\d .*)$", r"\1 1", text).rstrip("\n")
        rows = ["H%d H 0.%02d 0.13 0.2%d %g\n" % (i, 10 + 9 * i, i, share) for i in range(1, n + 1)]
        return text + "\n" + "".join(rows)
    return edit


@ROUTES
def test_missing_hydrogen_is_a_note(tmp_path, monkeypatch, route):
    status, said, written = convert(tmp_path, monkeypatch, {"a.cif": stated("NiO", "H2 Ni O", 4, edit=_hydrogens(4))},
                                    *route)
    assert (status, len(written)) == (0, 1) and said.count(HNOTE) == 1 and MAY not in said, said[-3000:]


@pytest.mark.parametrize("flags", [("--dimensionality", "0"), ("--atomspin", "Ni=1")], ids=["turned", "atomspin"])
def test_the_note_for_a_deck_written_from_another_file(tmp_path, monkeypatch, flags):
    _, said, _ = convert(tmp_path, monkeypatch, {"a.cif": stated("NiO", "H2 Ni O", 4, edit=_hydrogens(4))}, *flags)
    assert said.count(HNOTE) == 1, said[-3000:]


@pytest.mark.parametrize("case, numbers", [
    (dict(formula="H6 Ni O", z=4), "H24 but lists H0"), (dict(formula="D6 Ni O", z=4), "H24 but lists H0"),
    (dict(formula="H8 Ni4 O4", z=4, edit=_hydrogens(7)), "H8 but lists H7"),
    (dict(formula="H8 Ni4 O4", edit=_hydrogens(4)), "H8 but lists H4"),
    (dict(formula="H2 Ni O", edit=_hydrogens(4)), "H8 but lists H4"),
    (dict(formula="H2 Ni O", z=8, edit=lambda s: _oblique(_hydrogens(4)(s))), "H8 but lists H4"),
    (dict(formula="H2 Ni O", z=4, edit=_hydrogens(8, 0.5)), "H8 but lists H4")],
    ids=["none", "deuterium", "one", "no-z", "unit-no-z", "primitive", "occupancy"])
def test_the_numbers_of_the_note(tmp_path, case, numbers):
    (line,) = _line(tmp_path, stated(**case))
    assert line == HNOTE.replace("a.cif", "x.cif").replace("H8 but lists H4", numbers)


@pytest.mark.parametrize("case", [
    dict(formula="H2 Ni O", z=4, edit=_hydrogens(8)), dict(formula="H1 Ni O", z=4, edit=_hydrogens(8, 0.5)),
    dict(formula="D2 Ni O", z=4, edit=_hydrogens(8)), dict(formula="H D Ni O", z=4, edit=_hydrogens(8)),
    dict(formula="H2 Ni O", z=4, edit=lambda s: re.sub(r"(H\d) H ", r"\1 D ", _hydrogens(8)(s))),
    dict(formula="H0.99 Ni O", z=4, edit=_hydrogens(8, 0.49)), dict(formula="H1 Ni O", z=4, edit=_hydrogens(8)),
    dict(formula="Ni O", z=4), dict(formula="?", z=4, edit=_hydrogens(4))],
    ids=["all", "partial", "deuterium-stated", "both-stated", "deuterium-listed", "rounded", "more", "no-hydrogen",
         "unknown"])
def test_no_note(tmp_path, case):
    assert _line(tmp_path, stated(**case)) == []


def _line(tmp_path, text, name="x.cif"):
    from mace.utils.cif_symbols import read_cif
    path, lines = tmp_path / name, []
    path.write_text(text, encoding="utf-8")
    read_cif(path, warn=lines.append)
    return lines


def _half_nickel(text):
    text = text.replace("_atom_site_fract_z\n", "_atom_site_fract_z\n_atom_site_occupancy\n")
    return re.sub(r"(?m)^((Ni|O)\d .*)$", lambda m: m.group(1) + (" 0.5" if m.group(2) == "Ni" else " 1"), text)


def _roomy(text):
    return text.replace("4.17", "7.0")


def _oblique(text):
    """The primitive cell of a centered lattice has no three right angles: P 1, or the centered group's symbol."""
    return re.sub(r"(_cell_angle_\w+) 90\S*", r"\1 60", _roomy(text))


@pytest.mark.parametrize("case", [
    dict(formula="Ni O", z=4), dict(formula="Ni4 O4", z=4), dict(formula="Ni4 O4"), dict(formula="Ni O"), dict(z=4),
    dict(formula="Ni O", z=2), dict(formula="?", z=4), dict(formula="Ni O", z="?"), dict(formula="Ni O", z="4(0)"),
    dict(formula="Ni O", z=8, edit=_oblique), dict(formula="Ni O", z=16, edit=_oblique),
    dict(formula="Ni0.99 O", z=4), dict(formula="Ni1.005 O1.00", z=4),
    dict(formula="Ni0.5 O", z=4, edit=_half_nickel), dict(name="BN", formula="B N", z=1),
    dict(name="H2O", formula="H2 O", z=1), dict(name="chain-F", formula="C F", z=2), dict(name="H2", formula="H2", z=1),
    dict(formula="Ni O", z=12, edit=lambda s: s.replace("4.17", "3.0")),
    dict(formula="Ni O", z=8, edit=lambda s: s.replace("4.17", "5.0")),
    dict(formula="Ni O", z=4, edit=lambda s: s.replace("O5 O", "O5' O").replace("O6 O", "O6'' O"))],
    ids=["unit", "cell", "cell-no-z", "unit-no-z", "no-formula", "more-atoms", "unknown", "unknown-z", "esd",
         "primitive-2", "primitive-4", "rounded", "rounded-up", "partial", "slab", "molecule",
         "chain", "only-hydrogen", "no-room", "wrong-z", "apostrophes"])
def test_what_a_file_leaves_out_on_purpose_is_silent(tmp_path, case):
    assert _line(tmp_path, stated(**case)) == []


@pytest.mark.parametrize("case, words", [
    (dict(formula="Ni O", z=4, drop=6), "states 4 x (Ni O) in its cell, but its atoms give Ni2:"),
    (dict(formula="Ni O", z=8, edit=_roomy), "states 8 x (Ni O) in its cell, but its atoms give Ni4 O4:"),
    (dict(formula="Ni O", z=8, edit=lambda s: _oblique(s).replace("'P 1'", "'P 1 21/c 1'")),
     "states 8 x (Ni O) in its cell, but its atoms give Ni4 O4:"),
    (dict(formula="Ni O", z=4, drop=1), "states 4 x (Ni O) in its cell, but its atoms give Ni4 O3:"),
    (dict(formula="Ni4 O4", z=4, drop=1), "states the formula Ni4 O4, but its atoms give Ni4 O3:"),
    (dict(formula="Ni4 O4", drop=4), "states the formula Ni4 O4, but its atoms give Ni4:"),
    (dict(formula="Ni O", drop=4), "states the formula Ni O, but its atoms give Ni4:"),
    (dict(formula="H2 Ni O", z=4, drop=4), "states 4 x (H2 Ni O) in its cell, but its atoms give Ni4:")])
def test_missing_atoms_name_both_formulas(tmp_path, case, words):
    (line,) = _line(tmp_path, stated(**case))
    assert line == f"x.cif {words} {MAY}. Check it before you run."


@pytest.mark.parametrize("end", ["~", "~" + " " * 40, "\x1a", "END", "stop_", "~\n~"])
def test_a_stray_word_after_the_last_row(tmp_path, monkeypatch, end):
    """The atom list is complete: CRYSTAL's deck holds every atom, as before the check of the rows."""
    status, said, written = convert(tmp_path, monkeypatch, {"a.cif": cif("NiO").rstrip() + "\n" + end + "\n"})
    assert (status, len(written)) == (0, 1) and "the file is incomplete" not in said, said


def test_a_cut_row_before_a_stray_word_is_still_cut(tmp_path):
    from mace.utils.cif_symbols import CutShort, check_rows
    path = tmp_path / "a.cif"
    whole = cif("NiO").rstrip()
    for text in (whole.rsplit(" ", 1)[0] + "\n~\n~\n", whole.rsplit(" ", 2)[0] + "\nEND\n"):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(CutShort):
            check_rows(path)


@pytest.mark.parametrize("z", [None, 1])
def test_one_atom_of_a_large_cell(tmp_path, z):
    """Whole numbers are compared exactly: a slab of 72 atoms cut after 71 (ASE writes no Z)."""
    head = "data_x\n_chemical_formula_sum 'N P71'\n" + ("_cell_formula_units_Z %d\n" % z if z else "")
    rows = ["N1 N 0 0 0"] + ["P%d P %.4f 0.5 0.5" % (i, i / 72) for i in range(1, 72)]
    cell = "".join("_cell_%s %s\n" % (k, v) for k, v in zip(
        ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"), (200, 20, 20, 90, 90, 90)))
    text = head + cell + ("loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n"
                          "_atom_site_fract_z\n")
    assert _line(tmp_path, text + "\n".join(rows) + "\n") == []
    (line,) = _line(tmp_path, text + "\n".join(rows[:-1]) + "\n")
    assert "but its atoms give N P70" in line


def test_a_magnetic_cif(tmp_path):
    """Its cell is a multiple of the one Z is for: only the ratio of the elements counts; a cut row is refused."""
    from mace.utils.mcif import McifError, read_mcif
    path, lines = tmp_path / "x.mcif", []
    path.write_text(stated("NiO", "Ni O", 1), encoding="utf-8")
    read_mcif(path, warn=lines.append)
    assert lines == []
    path.write_text(stated("NiO", "Ni O", 1, drop=2), encoding="utf-8")
    read_mcif(path, warn=lines.append)
    assert len(lines) == 1 and "but its atoms give Ni4 O2" in lines[0]
    path.write_text(cut_row(cif("NiO")), encoding="utf-8")
    with pytest.raises(McifError, match=re.escape(UNREAD)):
        read_mcif(path)


def test_every_cif_of_the_repository_is_silent():
    from mace.utils import cif_symbols, mcif
    names = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files"], capture_output=True, text=True).stdout.split("\n")
    files = [REPO_ROOT / n for n in names if n.lower().endswith((".cif", ".mcif"))] or [
        p for p in (REPO_ROOT / "tests").rglob("*") if p.suffix.lower() in (".cif", ".mcif")]
    assert len(files) > 100
    lines, read = [], 0
    for path in files:
        cif_symbols.check_rows(path)
        reader = mcif.read_mcif if path.suffix.lower() == ".mcif" else cif_symbols.read_cif
        with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            try:
                reader(path, warn=lines.append)
                read += 1
            except Exception:  # boundary: the repository's refused examples have tests of their own
                continue
    assert lines == [] and read > 100


# --- the GUI ------------------------------------------------------------------------------------------------------

def test_the_gui_says_it_when_the_file_is_opened(tmp_path):
    from mace.gui import structures
    path = tmp_path / "x.cif"
    for text, warned in ((stated("NiO", "Ni O", 4), False), (stated("NiO", "Ni O", 4, drop=2), True),
                         (stated("NiO", "Ni0.5 O", 4, drop=2, edit=_half_nickel), True)):
        path.write_text(text, encoding="utf-8")
        assert (MAY in structures.read_structure(path)["source"].get("warning", "")) == warned
    path.write_text(stated("NiO", "H2 Ni O", 4, edit=_hydrogens(4)), encoding="utf-8")
    source = structures.read_structure(path)["source"]
    assert source["note"] == HNOTE.replace("a.cif", "x.cif") and "warning" not in source
    path.write_text(cut_row(cif("NiO")), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(UNREAD)):
        structures.read_structure(path)
    js = (REPO_ROOT / "mace" / "gui" / "static" / "app.js").read_text(encoding="utf-8")
    assert "esc(src.warning)" in js


def test_setup_lists_it_among_its_problems():
    from mace.gui.setup import problems_from
    line = f"a.cif states 4 x (Ni O) in its cell, but its atoms give Ni4 O2: {MAY}. Check it before you run."
    assert problems_from("MACE: " + line) == [{"severity": "warning", "source": "Setup", "message": line}]
    assert problems_from("MACE: " + HNOTE) == [{"severity": "info", "source": "Setup", "message": HNOTE}]


# --- an impossible cell -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("flags", [(), ("--atomspin", "Ni=1"), ("--code", "qe", "a.cif", "--batch"),
                                   ("--code", "lammps", "a.cif", "--batch")],
                         ids=["crystal", "atomspin", "qe", "lammps"])
def test_three_lengths_of_zero(tmp_path, monkeypatch, flags):
    """CRYSTAL wrote a deck with the cell 0 0 0; the others ended in a traceback."""
    text = re.sub(r"(_cell_length_\w) \S+", r"\1 0", cif("NiO"))
    status, said, written = convert(tmp_path, monkeypatch, {"a.cif": text}, *flags)
    assert status in (1, 2) and written == [] and "the lengths a 0, b 0 and c 0 form no cell" in said, said


@ROUTES
@pytest.mark.parametrize("tag, value, words", [
    ("_cell_length_a", "x4.17", "is not a finite number (_cell_length_a is x4.17)"),
    ("_cell_angle_gamma", None, "is not a finite number (_cell_angle_gamma is missing)"),
    ("_cell_length_b", "0", "b 0 and c 4.17 form no cell"),
    ("_cell_angle_gamma", "180", "beta 90 and gamma 180 form no cell")], ids=["letter", "missing", "zero", "angle"])
def test_an_impossible_cell_is_refused_and_the_next_file_written(tmp_path, monkeypatch, route, tag, value, words):
    text = re.sub(tag + r" \S+\n", "%s %s\n" % (tag, value) if value else "", cif("NiO"))
    status, said, written = convert(tmp_path, monkeypatch, {"a.cif": text, "MnO.cif": cif("MnO")}, *route)
    assert status == (1 if "--code" in route else 0), (status, said[-3000:])
    assert _folders(written) in (["MnO"], ["MnO/FM"]) and "a.cif: " in said and words in said


# --- refused while it is written ----------------------------------------------------------------------------------

@pytest.mark.parametrize("route", [(), QE], ids=["crystal", "qe"])
def test_a_file_refused_at_its_write_does_not_stop_the_folder(tmp_path, monkeypatch, route):
    """A P1 file with a broken operator: it is read and planned, and its ordering is refused at its write."""
    broken = cif("NiO").replace("loop_\n_atom_site", "loop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n'x,y,x'\n"
                                                    "loop_\n_atom_site", 1)
    status, said, written = convert(tmp_path, monkeypatch, {"NiO.cif": broken, "ZnO.cif": cif("MnO")}, *route, *FM)
    assert (status, _folders(written)) == (1 if route else 0, ["ZnO/FM"]), said[-3000:]
    assert "its symmetry operations give site Ni1 two different moments" in said


@pytest.mark.parametrize("route", [(), QE], ids=["crystal", "qe"])
def test_a_folder_of_which_every_file_is_refused(tmp_path, monkeypatch, route):
    broken = cif("NiO").replace("loop_\n_atom_site", "loop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n'x,y,x'\n"
                                                    "loop_\n_atom_site", 1)
    status, said, written = convert(tmp_path, monkeypatch, {"NiO.cif": broken, "a.cif": cut_row(cif("NiO"))}, *route,
                                    *FM)
    assert (status, written) == (1, []) and re.search(r"No (D12 file|QE input) was written for the 2 CIF", said)


def test_nothing_is_left_of_a_file_refused_at_its_write(tmp_path, monkeypatch):
    """Its .mcif and study without an input are taken back: the repaired file is written under its own name."""
    broken = cif("NiO").replace("loop_\n_atom_site", "loop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n'x,y,x'\n"
                                                    "loop_\n_atom_site", 1)
    convert(tmp_path, monkeypatch, {"NiO.cif": broken, "ZnO.cif": cif("MnO")}, *QE, *FM)
    assert not (tmp_path / "work" / "NiO").exists() and (tmp_path / "work" / "ZnO" / "FM").is_dir()


@pytest.mark.parametrize("first, second", [((), QE), (QE, ()), ((), ()), (QE, QE)],
                         ids=["crystal-qe", "qe-crystal", "crystal-crystal", "qe-qe"])
def test_a_second_study_in_the_same_folder(tmp_path, first, second):
    """Another code, or other moments, takes NiO-2 (MAG-SPEC 5.2): the folder's name is then not the file's stem."""
    import sys
    from helpers import MACE_CLI, mace_env
    for name in ("MnO", "NiO"):
        (tmp_path / f"{name}.cif").write_text(cif(name), encoding="utf-8")
    for flags in (first, second + ("--magnetic-moment", "Ni=1,Mn=4")):
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", *flags, *FM], cwd=tmp_path,
                           input="\n" * 300, env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"),
                           capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    for name in ("MnO", "NiO"):
        made = [f for f in (tmp_path / f"{name}-2" / "FM").iterdir() if f.suffix in (".d12", ".pwi")]
        assert len(made) == 1 and made[0].name.startswith(name + "_")


def test_an_error_of_the_program_is_not_said_as_a_bare_key():
    from mace.magnetic import cli, study
    assert cli.reason(KeyError("NiO-2")) == "internal error (KeyError: 'NiO-2')"
    assert cli.reason(study.Refused("no nickel")) == "no nickel"


def test_ctrl_c_stops_the_folder_and_leaves_no_study(tmp_path):
    from mace.magnetic import cli, study
    (tmp_path / "NiO.cif").write_text(cif("NiO"), encoding="utf-8")
    plan = cli.plan_folder([tmp_path / "NiO.cif"], study.Request(order="ferromagnetic"), code="crystal")

    def one(mcif, folder, entry):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        cli.expand_folder(plan, target=tmp_path / "out", run_one=one, run_plain=one, write=lambda s: None,
                          failed=lambda path, exc: None)
    assert not (tmp_path / "out" / "NiO").exists()


def test_what_forget_leaves(tmp_path):
    """An ordering with an input stays, and so does a folder with something else in it."""
    from mace.magnetic import cli, study
    (tmp_path / "NiO.cif").write_text(cif("NiO"), encoding="utf-8")
    request = study.Request(order="ferromagnetic", with_nm=True)

    def one(mcif, folder, entry):
        if mcif is None:
            raise ValueError("no")
        (folder / "x.d12").write_text("deck")
        return [folder / "x.d12"]
    with pytest.raises(ValueError, match="no"):
        cli.expand(cli.read_structure(tmp_path / "NiO.cif"), request, code="crystal", target=tmp_path, name="NiO",
                   run_one=one, write=lambda s: None, source=tmp_path / "NiO.cif")
    data = study._read_json(tmp_path / "NiO" / study.STUDY_FILE, study.SCHEMA)
    assert [(o["id"], o["inputs"]) for o in data["orderings"]] == [("FM", ["FM/x.d12"])]
    assert sorted(p.name for p in (tmp_path / "NiO").iterdir()) == ["FM", study.STUDY_FILE]


def test_the_writers_error_goes_to_the_caller_or_is_raised(tmp_path):
    from mace.magnetic import cli, study
    for name in ("MnO", "NiO"):
        (tmp_path / f"{name}.cif").write_text(cif(name), encoding="utf-8")
    files = [tmp_path / "MnO.cif", tmp_path / "NiO.cif"]
    plan = cli.plan_folder(files, study.Request(order="ferromagnetic"), code="crystal")
    done, told = [], []

    def one(mcif, folder, entry):
        if "MnO" in str(folder):
            raise ValueError("refused at its write")
        done.append(folder)
    cli.expand_folder(plan, target=tmp_path / "a", run_one=one, run_plain=one, write=lambda s: None,
                      failed=lambda path, exc: told.append((path.name, str(exc))))
    assert told == [("MnO.cif", "refused at its write")] and len(done) == 1
    with pytest.raises(ValueError, match="refused at its write"):
        cli.expand_folder(plan, target=tmp_path / "b", run_one=one, run_plain=one, write=lambda s: None)


# --- ni=2 ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("route", [(), QE], ids=["crystal", "qe"])
@pytest.mark.parametrize("files", [["NiO"], ["NiO", "MnO"]], ids=["one", "folder"])
def test_an_element_in_any_case(tmp_path, monkeypatch, route, files):
    made = {}
    for key in ("ni", "Ni"):
        base = tmp_path / key
        base.mkdir()
        status, said, written = convert(base, monkeypatch, {f + ".cif": cif(f) for f in files}, *route, *FM,
                                        "--magnetic-moment", key + "=1.5")
        assert status == 0 and "'magnetic-moment'" not in said, said[-3000:]
        made[key] = {w: re.sub(r"\bni=", "Ni=", (base / "work" / w).read_text(encoding="utf-8")) for w in written}
    assert made["ni"] == made["Ni"] and len(made["Ni"]) == len(files)


def _named(labels):
    from mace.core.structure import Structure
    from ase import Atoms
    atoms = Atoms("Co2C2", positions=[(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)], cell=(4, 4, 4), pbc=True)
    atoms.new_array("labels", __import__("numpy").array(labels, dtype=object), dtype=object)
    return Structure.from_ase(atoms, pbc=(True, True, True))


def test_a_label_that_is_an_element_in_another_case():
    from mace.magnetic import study
    key = study.moment_key
    assert key("co", _named(["Co1", "Co2", "C1", "C2"])) == "Co"
    assert key("Co", _named(["Co1", "Co2", "CO", "C2"])) == "Co"            # its own case: the element
    assert key("CO", _named(["CO", "CO", "C1", "C2"])) == "CO"              # the site is every cobalt
    assert key("NI", _named(["NI", "Co2", "C1", "C2"])) == "NI"             # no nickel here
    assert key("Co1", _named(["Co1", "Co2", "C1", "C2"])) == "Co1" and key(3, _named(["a"] * 4)) == 3
    for labels in (["Co1", "Co2", "CO", "C2"], ["CO", "Co2", "C1", "C2"]):
        with pytest.raises(study.Refused, match="CO is a site of this structure and could also be the element Co"):
            key("CO", _named(labels))
    with pytest.raises(study.Refused, match="names Co twice"):
        study.settle_moments({"co": 1, "Co": 2}, _named(["Co1", "Co2", "C1", "C2"]))


@pytest.mark.parametrize("route", [(), QE], ids=["crystal", "qe"])
def test_a_folder_names_the_file_of_the_clash(tmp_path, monkeypatch, route):
    files = {"MnO.cif": cif("MnO"), "NiO.cif": cif("NiO").replace("Ni1 Ni", "NI Ni")}
    status, said, written = convert(tmp_path, monkeypatch, files, *route, *FM, "--magnetic-moment", "NI=1.5")
    assert (status, written) == (2, []) and "NiO.cif: 'magnetic-moment': NI is a site of this structure" in said


def test_an_options_file_keeps_the_element():
    from mace.magnetic import study
    kept, left = study.Request(order="ferromagnetic", moments={"ni": 2, "Ni1": 1}).saved()
    assert kept["magnetic.moments"] == {"Ni": 2.0} and "Ni1" in left[0]
