"""MAG-c rows 1, 2, 3 and 5: Magnetic order in CRYSTAL's ``mace convert`` (MAG-SPEC §5.1, §5.2, §6.1, §11.2),
``mace_cli`` as a subprocess.

Row 1: the flags (one declaration with Quantum ESPRESSO's), ``--magnetic-list`` (the table, nothing written), the
refusals T-15 (``--atomspin``), T-15b (spin turned off in the options), T-15c (a typed ``not-set`` with another
typed magnetic flag; on both codes; a saved options file's keys stay accepted), a flag without an order.
Row 2: one deck per ordering in ``NiO/<id>/``, every file on the structure's stem, written by the existing ``.mcif``
route (the decks equal ``tests/data/mag_golden/crystal/``); several orderings and no pick write nothing (T-26);
``first:1``; Custom by atom number; Nonmagnetic on NiO (a study's ``NM``) and on diamond (a plain deck); T-24 for an
odd cell; a slab with two Ni in group 1 with T-13; spin off the 1.1.6 way writes no study.
Row 3: a folder under one rule (MAG-SPEC §11.2's six files): the summary, 12 decks, diamond's and the magnetic
CIF's decks equal to those of a run without the rule, no pick: nothing written, ids refused.
Row 5: the summary line of an order set; the options file keeps the saved subset only.
"""
import json
import re
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from mace.magnetic import specs, texts
from test_cli_code_qe import child_env, mace
from test_mag_b_study import NIO_CIF, p1_cif

GOLD = REPO_ROOT / "tests" / "data" / "mag_golden"
CRYSTAL_GOLD = GOLD / "crystal"
MCIF = REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
AFM = ("--magnetic-order", "antiferromagnetic", "--magnetic-cell", "2x")


pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def _diamond_cif(path):
    from test_mag_b_cli_block import _diamond
    p1_cif(path, _diamond())


@pytest.fixture(scope="module")
def options(tmp_path_factory):
    """The options file of the Enter path (every default), as an SP calculation."""
    w = tmp_path_factory.mktemp("opts")
    _diamond_cif(w / "diamond.cif")
    p = mace(child_env(w), "convert", cwd=w, stdin="\n" * 80)
    assert p.returncode == 0, p.stderr[-2000:]
    data = json.loads((w / "cif2d12_options.json").read_text(encoding="utf-8"))
    assert not any(k.startswith("magnetic") for k in data)
    return dict(data, calculation_type="SP")


def _work(tmp_path, options, name="w", files=("NiO",), **changes):
    w = tmp_path / name
    w.mkdir()
    for f in files:
        if f == "NiO":
            (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
        elif f == "diamond":
            _diamond_cif(w / "diamond.cif")
    (w / "cif2d12_options.json").write_text(json.dumps(dict(options, **changes), indent=2), encoding="utf-8")
    return w


def convert(tmp_path, work, *flags, columns="80", stdin=None, batch=True):
    return mace(child_env(tmp_path, COLUMNS=columns), "convert", *(("--batch",) if batch else ()), *flags, cwd=work,
                stdin=stdin)


def err(p):
    """The refusal line of a run (``mace.utils.ui.err`` marks it "[ERROR] " without a terminal)."""
    return re.sub(r"^\[ERROR\] ", "", p.stderr.strip())


def tree(root):
    return sorted(x.relative_to(root).as_posix() for x in Path(root).rglob("*") if x.is_file())


def group(deck_text):
    """The space group number a 3D deck is written in (the line after CRYSTAL's ``0 0 0``)."""
    lines = deck_text.splitlines()
    at = lines.index("CRYSTAL")
    return int(lines[at + 2].split()[0])


def atomspin(deck_text):
    lines = deck_text.splitlines()
    if "ATOMSPIN" not in lines:
        return None
    at = lines.index("ATOMSPIN")
    n = int(lines[at + 1])
    values = " ".join(lines[at + 2:at + 2 + n]).split()
    return list(zip(values[0::2], values[1::2]))[:n]


# --- row 1: the flags, the conflicts, --magnetic-list ---------------------------------------------------------------

def test_list_prints_the_table_and_writes_nothing(tmp_path, options):
    w = _work(tmp_path, options)
    before = tree(w)
    p = convert(tmp_path, w, *AFM, "--magnetic-list")
    assert p.returncode == 0, p.stderr[-2000:]
    want = (GOLD / "list_NiO.txt").read_text(encoding="utf-8").splitlines()
    got = p.stdout.splitlines()
    at = got.index(want[0])
    assert got[at:at + len(want)] == want
    assert tree(w) == before


def test_help_lists_the_flags_of_the_one_declaration(tmp_path):
    p = mace(child_env(tmp_path, COLUMNS="200"), "convert", "--help", cwd=tmp_path)
    assert p.returncode == 0
    flags = re.findall(r"^\s+(--magnetic-[a-z-]+)", p.stdout, re.M)
    assert flags == [f.cli_flag for f in specs.FIELDS] + ["--magnetic-list"]


@pytest.mark.parametrize("flags, other", [(("--atomspin", "Ni=1"), "Starting spins")], ids=["atomspin"])
def test_an_order_with_atomspin_is_refused(tmp_path, options, flags, other):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, "--magnetic-order", "ferromagnetic", *flags)
    assert p.returncode == 2
    assert err(p) == "mace convert: " + texts.T15.format(other=other)
    assert tree(w) == ["NiO.cif", "cif2d12_options.json"]


def test_an_order_with_spin_off_in_the_options_is_refused(tmp_path, options):
    w = _work(tmp_path, options, is_spin_polarized=False)
    p = convert(tmp_path, w, "--magnetic-order", "ferromagnetic")
    assert p.returncode == 2
    assert err(p) == "mace convert: " + texts.T15B["cli"].format(Order="Ferromagnetic")


def test_nonmagnetic_with_the_options_spin_on_is_not_t25(tmp_path, options):
    """CRYSTAL's parser has no spin flag and every saved options file holds is_spin_polarized True: Nonmagnetic
    drives the spin setting (MAG-SPEC §4.1), so T-25 is never met here."""
    w = _work(tmp_path, options, is_spin_polarized=True)
    p = convert(tmp_path, w, "--magnetic-order", "nonmagnetic")
    assert p.returncode == 0, p.stderr[-2000:]
    assert texts.T25 not in p.stderr


@pytest.mark.parametrize("flags, named", [(("--magnetic-cell", "2x"), "--magnetic-cell"),
                                          (("--magnetic-list",), "--magnetic-list"),
                                          (("--magnetic-moment", "Ni=1"), "--magnetic-moment")],
                         ids=["cell", "list", "moment"])
def test_t15c_not_set_takes_no_other_magnetic_flag(tmp_path, options, flags, named):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, "--magnetic-order", "not-set", *flags)
    assert p.returncode == 2
    assert err(p) == "mace convert: " + texts.T15C.format(flag=named)
    assert tree(w) == ["NiO.cif", "cif2d12_options.json"]


def test_t15c_keeps_a_saved_files_keys_and_not_set_wins(tmp_path, options):
    w = _work(tmp_path, options, magnetic_order="antiferromagnetic", magnetic_cell="2x", magnetic_pick="all")
    p = convert(tmp_path, w, "--magnetic-order", "not-set")
    assert p.returncode == 0, p.stderr[-2000:]
    assert not (w / "NiO").exists() and len([x for x in w.iterdir() if x.suffix == ".d12"]) == 1


def test_t15c_on_the_quantum_espresso_route(tmp_path):
    w = tmp_path / "qe"
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.cif",
             "--magnetic-order", "not-set", "--magnetic-cell", "2x", cwd=w)
    assert p.returncode == 2
    assert texts.T15C.format(flag="--magnetic-cell") in p.stderr
    assert tree(w) == ["NiO.cif"]


def test_a_flag_without_an_order_is_refused(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, "--magnetic-cell", "2x")
    assert p.returncode == 2
    assert err(p) == "mace convert: " + texts.NEEDS_ORDER.format(flag="--magnetic-cell")


# --- row 2: writing the orderings -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def nio_all(tmp_path_factory, options):
    t = tmp_path_factory.mktemp("all")
    w = _work(t, options)
    p = convert(t, w, *AFM, "--magnetic-pick", "all", "--magnetic-with-fm", "--magnetic-with-nm")
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    return w, p


def test_four_folders_one_stem_and_the_study_file(nio_all):
    w, _ = nio_all
    decks = sorted(x for x in tree(w) if x.endswith(".d12"))
    assert [d.split("/")[1] for d in decks] == ["AFM-1", "AFM-2", "FM", "NM"]
    assert all(d.startswith("NiO/") for d in decks)
    names = [d.split("/")[-1] for d in decks]
    assert all(n.startswith("NiO_") and "AFM" not in n and "FM" not in n for n in names)
    assert (w / "NiO" / "magnetic_orderings.json").is_file()
    study = json.loads((w / "NiO" / "magnetic_orderings.json").read_text(encoding="utf-8"))
    assert sorted(o["id"] for o in study["orderings"]) == ["AFM-1", "AFM-2", "FM", "NM"]
    assert all(len(o["inputs"]) == 1 and o["inputs"][0] == "%s/%s" % (o["id"], names[0]) for o in study["orderings"])


@pytest.mark.parametrize("ident, number, spins", [("FM", 225, None), ("AFM-1", 123, None), ("AFM-2", 166, None),
                                                  ("NM", 225, None)])
def test_each_deck_its_group_and_its_spins(nio_all, ident, number, spins):
    w, _ = nio_all
    deck = next((w / "NiO" / ident).glob("*.d12"))
    text = deck.read_text(encoding="utf-8")
    assert group(text) == number
    pairs = atomspin(text)
    if ident == "NM":
        assert pairs is None and "\nSPIN\n" not in "\n" + text
    elif ident == "FM":
        assert pairs and all(s == "1" for _, s in pairs)
    elif ident == "AFM-2":
        assert sorted(s for _, s in pairs) == ["-1", "1"]
    assert text == (CRYSTAL_GOLD / ("%s.d12" % ident)).read_text(encoding="utf-8")


def test_several_orderings_and_no_pick_write_nothing(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *AFM)
    assert p.returncode == 2
    assert err(p) == ("mace convert: 2 orderings fit; name the ones to write with --magnetic-pick (ids, "
                                "numbers, all or first:N)")
    assert tree(w) == ["NiO.cif", "cif2d12_options.json"]


def test_first_one_writes_afm1_alone(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *AFM, "--magnetic-pick", "first:1")
    assert p.returncode == 0, p.stderr[-2000:]
    assert [d.split("/")[1] for d in tree(w) if d.endswith(".d12")] == ["AFM-1"]


def test_custom_by_atom_number_writes_custom_in_123(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, "--magnetic-order", "custom", "--magnetic-moment", "1=2,2=2,3=-2,4=-2")
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    deck = next((w / "NiO" / "CUSTOM").glob("*.d12"))
    assert group(deck.read_text(encoding="utf-8")) == 123


def test_nonmagnetic_on_nio_is_a_study_and_on_diamond_a_plain_deck(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, "--magnetic-order", "nonmagnetic")
    assert p.returncode == 0, p.stderr[-2000:]
    assert (w / "NiO" / "magnetic_orderings.json").is_file() and list((w / "NiO" / "NM").glob("NiO_*.d12"))
    d = _work(tmp_path, options, name="d", files=("diamond",))
    q = convert(tmp_path, d, "--magnetic-order", "nonmagnetic")
    assert q.returncode == 0, q.stderr[-2000:]
    decks = [x for x in tree(d) if x.endswith(".d12")]
    assert len(decks) == 1 and "/" not in decks[0] and not list(d.rglob("magnetic_ordering*.json"))
    assert "\nSPIN\n" not in "\n" + (d / decks[0]).read_text(encoding="utf-8")


def test_spin_off_the_old_way_writes_no_study(tmp_path, options):
    w = _work(tmp_path, options, is_spin_polarized=False)
    p = convert(tmp_path, w)
    assert p.returncode == 0, p.stderr[-2000:]
    assert [x for x in tree(w) if x.endswith(".d12")] == ["NiO_CRYSTAL_SP_symm_%s" % next(
        x for x in tree(w) if x.endswith(".d12")).split("_symm_", 1)[1]]
    assert not (w / "NiO").exists()


CUO_LIKE = """data_cuo
_cell_length_a 3.0
_cell_length_b 3.5
_cell_length_c 4.0
_cell_angle_alpha 90
_cell_angle_beta 95
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
_symmetry_Int_Tables_number 1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cu1 Cu 0.0 0.0 0.0
O1 O 0.5 0.5 0.5
"""


def test_an_odd_cell_without_spin_gets_t24(tmp_path, options):
    w = _work(tmp_path, options, files=())
    (w / "cuo.cif").write_text(CUO_LIKE, encoding="utf-8")
    p = convert(tmp_path, w, "--magnetic-order", "nonmagnetic")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "Note: " + texts.T24.format(n=37) in p.stdout


SLAB = """data_ni2
_cell_length_a 2.5
_cell_length_b 5.0
_cell_length_c 20.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
_symmetry_Int_Tables_number 1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0.0 0.0 0.5
Ni2 Ni 0.0 0.5 0.5
O1 O 0.5 0.0 0.5
O2 O 0.5 0.5 0.5
"""


def test_a_slab_with_two_ni_is_written_in_group_1_with_t13(tmp_path, options):
    w = _work(tmp_path, options, files=())
    (w / "ni2.cif").write_text(SLAB, encoding="utf-8")
    p = convert(tmp_path, w, "--magnetic-order", "antiferromagnetic", "--magnetic-pick", "all")
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    assert texts.T13 in " ".join(p.stdout.split())
    deck = next((w / "ni2").rglob("*.d12")).read_text(encoding="utf-8").splitlines()
    assert deck[deck.index("SLAB") + 1].split()[0] == "1"


# --- row 3: a folder under one rule -----------------------------------------------------------------------------------

from test_mag_b_cli_block import folder  # noqa: E402,F401  (MAG-SPEC §11.2's six files)


def _folder_work(tmp_path, folder, options, name):
    d, files = folder
    w = tmp_path / name
    shutil.copytree(d, w)
    (w / "cif2d12_options.json").write_text(json.dumps(options, indent=2), encoding="utf-8")
    return w


def test_a_folder_is_written_under_one_rule(tmp_path, folder, options):
    w = _folder_work(tmp_path, folder, options, "rule")
    p = convert(tmp_path, w, *AFM, "--magnetic-pick", "first:2", "--magnetic-with-fm", columns="120")
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    want = (GOLD / "folder_summary.txt").read_text(encoding="utf-8").splitlines()
    got = p.stdout.splitlines()
    at = got.index(want[0])
    assert got[at:at + len(want)] == want
    decks = [x for x in tree(w) if x.endswith(".d12")]
    assert len(decks) == 12, decks
    plain = _folder_work(tmp_path, folder, options, "plain")
    q = convert(tmp_path, plain)
    assert q.returncode == 0, q.stderr[-2000:]
    for name in ("diamond", "NiO_afm"):
        mine = [x for x in decks if x.startswith(name + "_")]
        theirs = [x for x in tree(plain) if x.startswith(name + "_") and x.endswith(".d12")]
        assert mine == theirs and len(mine) == 1
        assert (w / mine[0]).read_bytes() == (plain / theirs[0]).read_bytes()


def test_a_folder_without_a_pick_writes_nothing_and_ids_are_refused(tmp_path, folder, options):
    w = _folder_work(tmp_path, folder, options, "nopick")
    before = tree(w)
    p = convert(tmp_path, w, *AFM, "--magnetic-with-fm")
    assert p.returncode == 2
    assert err(p) == "mace convert: " + texts.T33["need_pick"]
    assert tree(w) == before
    q = convert(tmp_path, w, *AFM, "--magnetic-pick", "AFM-1")
    assert q.returncode == 2
    assert err(q) == "mace convert: " + texts.T33["ids_refused"]
    assert tree(w) == before


# --- row 5: the summary line and the saved options ----------------------------------------------------------------------

def test_the_summary_names_the_order_only_when_one_is_set(tmp_path, options):
    w = _work(tmp_path, options)
    p = convert(tmp_path, w, *AFM, "--magnetic-pick", "AFM-2")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "Magnetic order: Antiferromagnetic, AFM-2" in p.stdout.splitlines()
    v = _work(tmp_path, options, name="v")
    q = convert(tmp_path, v)
    assert q.returncode == 0 and "Magnetic order" not in q.stdout


def test_the_options_file_keeps_the_saved_subset(tmp_path, options):
    w = _work(tmp_path, options)
    (w / "cif2d12_options.json").unlink()
    p = convert(tmp_path, w, *AFM, "--magnetic-pick", "AFM-2", "--magnetic-with-fm", "--save-options",
                batch=False, stdin="\n" * 80)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    saved = json.loads((w / "cif2d12_options.json").read_text(encoding="utf-8"))
    mag = {k: v for k, v in saved.items() if k.startswith("magnetic")}
    assert mag == {"magnetic_order": "antiferromagnetic", "magnetic_cell": "2x", "magnetic_with_fm": True,
                   "magnetic_with_nm": False, "magnetic_symprec": 1e-05}, mag
    assert texts.SAVED_NOTE.format(what=texts.LEFT_OUT["pick"].format(value="AFM-2")) in p.stdout
