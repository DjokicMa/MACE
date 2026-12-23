"""``mace convert`` with an order set (CRYSTAL and Quantum ESPRESSO), ``mace_cli`` as a subprocess:

- a CIF without readable atoms beside good ones is named and left out, the others are written, and the exit status is
  the one of a folder without an order (CRYSTAL 0 when something was written, QE and LAMMPS 1); it ended in a
  traceback, or QE's question reported every good file as unreadable;
- ``--magnetic-moment`` for a site label or an atom number the structure lacks is refused in the words of
  ``--atomspin`` (exit status 2); for an element it lacks it is a Note, since a saved options file keeps the moments
  by element for other structures. It was ignored without a message.
"""
import subprocess
import sys

import pytest

from helpers import MACE_CLI, mace_env
from test_cif_replaced import cif

pytest.importorskip("ase")
pytest.importorskip("spglib")

BAD = "data_x\n"
FM = ("--magnetic-order", "ferromagnetic")
AFM = ("--magnetic-order", "antiferromagnetic", "--magnetic-cell", "2x", "--magnetic-pick", "first:1")
UNREAD = "it could not be read as a CIF file"
SITES = "(its sites: Mn1, Mn2, Mn3, Mn4, O5, O6, O7, O8)"


def convert(tmp_path, files, *flags, stdin="\n" * 300):
    """(exit status, all it printed, the inputs written) of ``mace convert`` in a folder of ``files``."""
    work = tmp_path / "work"
    work.mkdir()
    for name in files:
        (work / name).write_text(BAD if "bad" in name else cif(name.split(".")[0]), encoding="utf-8")
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", *flags], cwd=work, input=stdin,
                       env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"), capture_output=True, text=True,
                       timeout=300)
    said = p.stdout + p.stderr
    assert "Traceback" not in said, said[-3000:]
    return p.returncode, said, sorted(str(f.relative_to(work)) for f in work.rglob("*")
                                      if f.suffix in (".d12", ".pwi", ".lmp"))


def _folders(written):
    return [w.rsplit("/", 1)[0] if "/" in w else w.split("_")[0] for w in written]


# --- a file without readable atoms --------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["a_bad.cif", "z_bad.cif"])
@pytest.mark.parametrize("flags, folders", [((), ["MnO", "NiO"]), (FM, ["MnO/FM", "NiO/FM"]),
                                            (AFM, ["MnO/AFM-1", "NiO/AFM-1"])], ids=["default", "fm", "afm"])
def test_crystal_leaves_out_an_unreadable_file(tmp_path, bad, flags, folders):
    status, said, written = convert(tmp_path, ["MnO.cif", bad, "NiO.cif"], *flags)
    assert (status, _folders(written)) == (0, folders), said[-3000:]
    assert f"{bad}: " in said and "Error processing" in said


def test_crystal_asks_the_order_beside_an_unreadable_file(tmp_path):
    """The question itself (the defaults screen, then 3: Ferromagnetic) counts every file and reads the good ones."""
    status, said, written = convert(tmp_path, ["MnO.cif", "bad.cif", "NiO.cif"], stdin="\n3\n" + "\n" * 300)
    assert "2 of 3 files hold elements that can carry a magnetic moment (Mn, Ni)." in said, said[-3000:]
    assert (status, _folders(written)) == (0, ["MnO/FM", "NiO/FM"]), said[-3000:]


@pytest.mark.parametrize("files", [["bad.cif"], ["bad.cif", "bad2.cif"]], ids=["one", "two"])
def test_crystal_with_no_readable_file_ends_with_status_1(tmp_path, files):
    status, said, written = convert(tmp_path, files, *FM)
    assert (status, written) == (1, []) and f"Error processing bad.cif: {UNREAD}" in said, said[-3000:]
    assert f"No D12 file was written for the {len(files)} CIF file(s)" in said


def test_crystal_atomspin_beside_an_unreadable_file(tmp_path):
    status, said, written = convert(tmp_path, ["NiO.cif", "bad.cif"], "--atomspin", "Ni=1")
    assert (status, _folders(written)) == (0, ["NiO"]) and f"bad.cif: {UNREAD}" in said, said[-3000:]


@pytest.mark.parametrize("bad", ["a_bad.cif", "MnA_bad.cif", "z_bad.cif"])
@pytest.mark.parametrize("flags, folders", [((), ["MnO", "NiO"]), (("--batch",) + FM, ["MnO/FM", "NiO/FM"])],
                         ids=["default", "fm"])
def test_qe_leaves_out_an_unreadable_file(tmp_path, bad, flags, folders):
    status, said, written = convert(tmp_path, ["MnO.cif", bad, "NiO.cif"], "--code", "qe", "--cif-dir", ".", *flags)
    assert (status, _folders(written)) == (1, folders), said[-3000:]
    assert said.count(UNREAD) == 1 and f"Error processing {bad}: {UNREAD}" in said


@pytest.mark.parametrize("bad", ["A_bad.cif", "bad.cif"])
def test_qe_order_answered_at_the_question_keeps_the_status(tmp_path, bad):
    """The order is answered at the first good file's question: an unreadable file before it counts too."""
    status, said, written = convert(tmp_path, ["MnO.cif", bad, "NiO.cif"], "--code", "qe", "--cif-dir", ".",
                                    stdin="\n\n\n3\n" + "\n" * 300)
    assert (status, _folders(written)) == (1, ["MnO/FM", "NiO/FM"]), said[-3000:]
    assert f"Error processing {bad}: {UNREAD}" in said


def test_qe_with_no_readable_file(tmp_path):
    status, said, written = convert(tmp_path, ["bad.cif"], "--code", "qe", "--cif-dir", ".", "--batch", *FM)
    assert (status, written) == (1, []) and "No QE input was written for the 1 CIF file(s)" in said, said[-3000:]


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_one_unreadable_file_is_named(tmp_path, code):
    status, said, written = convert(tmp_path, ["bad.cif"], "--code", code, "bad.cif", "--batch")
    assert (status, written) == (1, []) and f"Error processing bad.cif: {UNREAD}" in said, said[-3000:]


CUT = cif("NiO").rsplit("\n", 2)[0][:-12]
SORTS = pytest.mark.parametrize("bad", [CUT, "not a CIF\n", CUT[:60], cif("NiO").replace("Ni2 Ni", "Qq2 Qq")],
                                ids=["cut-row", "prose", "cut-cell", "element"])


@SORTS
@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_any_failure_of_the_reader_is_named(tmp_path, monkeypatch, bad, code):
    """ASE raises another error for each sort of broken file: AssertionError, IndexError, KeyError, RuntimeError."""
    monkeypatch.setitem(globals(), "BAD", bad)
    status, said, written = convert(tmp_path, ["bad.cif"], "--code", code, "bad.cif", "--batch")
    assert (status, written) == (1, []) and f"Error processing bad.cif: {UNREAD}" in said, said[-3000:]


@SORTS
def test_crystal_atomspin_beside_any_broken_file(tmp_path, monkeypatch, bad):
    monkeypatch.setitem(globals(), "BAD", bad)
    status, said, written = convert(tmp_path, ["NiO.cif", "bad.cif"], "--atomspin", "Ni=1")
    assert status == 0 and "NiO" in _folders(written) and f"bad.cif: {UNREAD}" in said, said[-3000:]


def test_lammps_leaves_out_an_unreadable_file(tmp_path):
    """No order there: this one held before."""
    status, said, written = convert(tmp_path, ["MnO.cif", "bad.cif"], "--code", "lammps", "--cif-dir", ".", "--batch")
    assert (status, _folders(written)) == (1, ["MnO"]) and f"Error processing bad.cif: {UNREAD}" in said


def test_a_caller_that_does_not_ask_for_them_still_gets_the_error(tmp_path):
    """The GUI's batch and the workflow planner pair the plan's rows with their files."""
    from mace.magnetic import cli, study
    (tmp_path / "bad.cif").write_text(BAD, encoding="utf-8")
    with pytest.raises(Exception, match=UNREAD):
        cli.plan_folder([tmp_path / "bad.cif"], study.Request(order="ferromagnetic"), code="crystal")


# --- a moment for what the structure lacks ------------------------------------------------------------------------

CODES = pytest.mark.parametrize("code", [(), ("--code", "qe", "MnO.cif", "--batch")], ids=["crystal", "qe"])


@CODES
@pytest.mark.parametrize("moment, words", [("Ni1=2", f"the structure has no site Ni1 {SITES}"),
                                           ("Mn=2,Mn9=1", f"the structure has no site Mn9 {SITES}"),
                                           ("9=2", "the structure has no atom 9 (it has 8)")])
def test_a_moment_for_a_missing_site_is_refused(tmp_path, code, moment, words):
    status, said, written = convert(tmp_path, ["MnO.cif"], *code, *FM, "--magnetic-moment", moment)
    assert (status, written) == (2, []) and f"MnO.cif: 'magnetic-moment': {words}" in said, said[-3000:]


def test_the_words_are_those_of_atomspin(tmp_path):
    status, said, written = convert(tmp_path, ["MnO.cif"], "--atomspin", "Ni1=1")
    assert (status, written) == (2, []) and f"MnO.cif: 'atomspin': the structure has no site Ni1 {SITES}" in said


@CODES
def test_a_moment_for_a_missing_element_is_a_note(tmp_path, code):
    status, said, written = convert(tmp_path, ["MnO.cif"], *code, *FM, "--magnetic-moment", "Ni=2")
    assert (status, _folders(written)) == (0, ["MnO/FM"]), said[-3000:]
    assert said.count("Note: 'magnetic-moment': the structure has no Ni\n") == 1


@pytest.mark.parametrize("code", [(), ("--code", "qe", "--cif-dir", ".", "--batch")], ids=["crystal", "qe"])
def test_in_a_folder_only_an_element_of_no_file_is_said(tmp_path, code):
    status, said, written = convert(tmp_path, ["MnO.cif", "NiO.cif"], *code, *FM, "--magnetic-moment", "Ni=2,Fe=3")
    assert (status, _folders(written)) == (0, ["MnO/FM", "NiO/FM"]), said[-3000:]
    assert "'magnetic-moment': no structure has Fe" in said and "has Ni" not in said and "has no Ni" not in said


@CODES
def test_moments_of_sites_it_has_are_silent(tmp_path, code):
    """An element with one of its own sites is a rule of the moments (the site wins), not a mistake."""
    status, said, written = convert(tmp_path, ["MnO.cif"], *code, *FM, "--magnetic-moment", "Mn=3,Mn1=4,2=4")
    assert (status, _folders(written)) == (0, ["MnO/FM"]) and "'magnetic-moment'" not in said, said[-3000:]
