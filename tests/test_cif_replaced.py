"""What MACE read of a CIF belongs to the file's content: a second CIF at the same path is read again.

``mace convert`` keeps the atoms and the kind (3D, slab, chain, molecule) it read of a CIF, so a folder is read once
for its questions and its decks. Both were kept by path alone: a CIF replaced while the questions were open, or a
second structure at one path in one process, gave a deck with the first structure's atoms or kind, without a message.

Now the deck is written for the file as it is. A file that became another kind gets one warning, or, when an answer
does not apply to the new kind (a target pressure on a slab), an error and no deck. For another content of the same
kind, atom numbers and a group named by its number refuse the file; a k-point mesh, a phonon supercell and spins by
site label are used, with one warning; without any of these nothing is said.

The CIFs are written here by hand, and every expected atom list is that of the CIF text.
"""
import os
import re
import select
import shutil
import subprocess
import sys
import time

import pytest

from helpers import MACE_CLI, mace_env

pytest.importorskip("ase")
pytest.importorskip("spglib")

NUMBERS = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Na": 11, "Mg": 12, "S": 16, "Cl": 17, "Mn": 25, "Ni": 28}


def _water(oxygen, d):
    return (15, 15, 15, 90, 90, 90), [(oxygen, .5, .5, .5), ("H", .5 + .79 * d / 15, .5, .5 + .61 * d / 15),
                                      ("H", .5 - .79 * d / 15, .5, .5 + .61 * d / 15)], "MOLECULE"


def _zigzag(a, side, y):
    """A planar -CX=CX- chain along a, 16 Å on the other two sides."""
    return (a, 16, 16, 90, 90, 90), [("C", 0, .5 + .33 / 16, .5), ("C", .5, .5 - .33 / 16, .5),
                                     (side, 0, .5 + y / 16, .5), (side, .5, .5 - y / 16, .5)], "POLYMER"


FCC = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
HOLES = [(.5, .5, .5), (.5, 0, 0), (0, .5, 0), (0, 0, .5)]


def _rocksalt(a, metal, anion):
    return (a, a, a, 90, 90, 90), [(metal, *x) for x in FCC] + [(anion, *x) for x in HOLES]


#: (cell, atoms, the deck's keyword) of each structure
STRUCTURES = {
    "NaCl": (*_rocksalt(5.64, "Na", "Cl"), "CRYSTAL"),
    "MgO": (*_rocksalt(4.21, "Mg", "O"), "CRYSTAL"),
    "NiO": (*_rocksalt(4.17, "Ni", "O"), "CRYSTAL"),
    "MnO": (*_rocksalt(4.44, "Mn", "O"), "CRYSTAL"),
    # one honeycomb layer, 20 Å of vacuum along c (written as it is) or along a (turned for the deck)
    "BN": ((2.51, 2.51, 20, 90, 90, 120), [("B", 1 / 3, 2 / 3, .5), ("N", 2 / 3, 1 / 3, .5)], "SLAB"),
    "BN-a": ((20, 2.51, 2.51, 120, 90, 90), [("B", .5, 1 / 3, 2 / 3), ("N", .5, 2 / 3, 1 / 3)], "SLAB"),
    "graphene-a": ((20, 2.46, 2.46, 120, 90, 90), [("C", .5, 1 / 3, 2 / 3), ("C", .5, 2 / 3, 1 / 3)], "SLAB"),
    "MnO-sheet": ((4, 4, 20, 90, 90, 90), [("Mn", 0, 0, .5), ("Mn", .5, .5, .5), ("O", .5, 0, .5), ("O", 0, .5, .5)],
                  "SLAB"),
    "graphene": ((2.46, 2.46, 20, 90, 90, 120), [("C", 1 / 3, 2 / 3, .5), ("C", 2 / 3, 1 / 3, .5)], "SLAB"),
    "chain-H": _zigzag(2.45, "H", 1.42), "chain-F": _zigzag(2.5, "F", 1.7),
    "H2O": _water("O", .96), "H2S": _water("S", 1.34),
    # H2 in a box: 15 Å on every side
    "H2": ((15, 15, 15, 90, 90, 90), [("H", .5, .5, .475), ("H", .5, .5, .525)], "MOLECULE"),
}


def cif(name):
    cell, atoms, _ = STRUCTURES[name]
    keys = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    return ("data_x\n" + "".join(f"_cell_{k} {v}\n" for k, v in zip(keys, cell))
            + "_symmetry_space_group_name_H-M 'P 1'\n_symmetry_Int_Tables_number 1\nloop_\n_atom_site_label\n"
              "_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
            + "".join(f"{el}{i} {el} {x:.10f} {y:.10f} {z:.10f}\n" for i, (el, x, y, z) in enumerate(atoms, 1)))


def read_deck(text):
    """(the geometry keyword, the elements' atomic numbers) of a deck."""
    lines = text.splitlines()
    kind = next(x for x in lines if x in ("CRYSTAL", "SLAB", "POLYMER", "MOLECULE"))
    return kind, {int(m) for m in re.findall(r"^(\d+)(?: +-?\d+\.\d+){3}", text, re.M)}


def of(name):
    """What ``read_deck`` must give for a structure: from the CIF's own atoms."""
    _, atoms, kind = STRUCTURES[name]
    return kind, {NUMBERS[a[0]] for a in atoms}


def only_deck(folder):
    (deck,) = folder.glob("*.d12")
    return deck.read_text(encoding="utf-8")


# ---------------------------------------------------------------- one process, one path

@pytest.fixture
def options():
    from mace.codes.crystal.d12.d12_config import config_to_cif_options
    return config_to_cif_options({"calculation_type": "SP", "method": "DFT", "functional": "PBE",
                                  "basis_set": "POB-TZVP-REV2", "basis_set_type": "INTERNAL"})


def _convert(folder, name, options):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    for old in folder.glob("*.d12"):
        old.unlink()
    (folder / "x.cif").write_text(cif(name), encoding="utf-8")
    assert C.process_cifs(str(folder), dict(options), str(folder), interactive=False) == (1, 1)
    return only_deck(folder)


@pytest.mark.parametrize("first, second", [("NaCl", "BN"), ("BN", "NaCl"), ("BN-a", "graphene-a"),
                                           ("NaCl", "graphene-a"), ("graphene-a", "NaCl"), ("BN", "H2")])
def test_two_structures_at_one_path_each_get_their_own_deck(tmp_path, options, first, second):
    assert read_deck(_convert(tmp_path, first, options)) == of(first)
    got = _convert(tmp_path, second, options)
    assert read_deck(got) == of(second)
    alone = tmp_path / "alone"
    alone.mkdir()
    assert got == _convert(alone, second, options)


def test_a_file_of_the_same_size_and_time_is_read_again(tmp_path):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    path = tmp_path / "x.cif"
    bulk, sheet = cif("NaCl"), cif("BN")
    size = max(len(bulk), len(sheet))
    for text, kind in ((bulk, "CRYSTAL"), (sheet, "SLAB")):
        path.write_text(text + "#" * (size - len(text)), encoding="utf-8")
        os.utime(path, ns=(10 ** 18, 10 ** 18))
        assert C.detected_kind(str(path))[0] == kind


def test_a_magnetic_cif_replaced_after_its_kind_was_read_is_read_again(tmp_path, options):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    path = tmp_path / "x.mcif"
    moments = ("loop_\n_space_group_symop_magn_operation.id\n_space_group_symop_magn_operation.xyz\n1 x,y,z,+1\nloop_\n"
               "_atom_site_moment.label\n_atom_site_moment.crystalaxis_x\n_atom_site_moment.crystalaxis_y\n"
               "_atom_site_moment.crystalaxis_z\n")
    for name in ("NiO", "MnO"):
        path.write_text(cif(name) + moments + "".join(f"{name[:2]}{i} 0 0 {m}\n" for i, m in enumerate(
            (2, 2, -2, -2), 1)), encoding="utf-8")
        if name == "NiO":
            assert C.detected_kind(str(path))[0] == "CRYSTAL"
    assert C.process_cifs(str(tmp_path), dict(options, dimensionality="CRYSTAL", is_spin_polarized=True), str(tmp_path),
                          interactive=False) == (1, 1)
    text = only_deck(tmp_path)
    assert read_deck(text) == of("MnO") and "ATOMSPIN" in text


def test_a_file_that_changes_while_it_is_read_is_not_kept(tmp_path):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    path, store = tmp_path / "x.cif", {}
    path.write_text("one", encoding="utf-8")

    def read():
        old = path.read_text(encoding="utf-8")
        path.write_text("two", encoding="utf-8")
        return old
    assert C._kept(store, "x", str(path), read) == "one" and store == {}


def test_the_turned_cell_does_not_outlive_its_deck(tmp_path, options):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    spins = dict(options, atomspin={"B": 1}, is_spin_polarized=True)
    _convert(tmp_path, "BN-a", options)
    path = str(tmp_path / "x.cif")
    # the file's own cell, vacuum along a: 20 Å
    assert C._cif_atoms(path).cell.lengths()[0] == pytest.approx(20)
    text = _convert(tmp_path, "BN-a", spins)            # and the starting spins' cell is still the turned one
    assert read_deck(text) == of("BN-a") and "ATOMSPIN" in text
    cell = text.splitlines()[text.splitlines().index("SLAB") + 2].split()
    assert [float(x) for x in cell[:2]] == pytest.approx([2.51] * len(cell[:2]))
    assert C._cif_atoms(path).cell.lengths()[0] == pytest.approx(20)


@pytest.mark.parametrize("first, second", [("BN-a", "H2"), ("graphene-a", "H2")])
def test_the_hand_off_writer_at_one_path(tmp_path, first, second):
    from mace.codes.crystal import handoff_in
    for name in (first, second):
        (tmp_path / "x.cif").write_text(cif(name), encoding="utf-8")
        deck = handoff_in.plan_sample(tmp_path / "x.cif", "SP", tmp_path / "work")[0]
        assert read_deck(deck.read_text(encoding="utf-8")) == of(name)


def test_the_planner_shows_the_kind_of_the_file_as_it_is(tmp_path):
    from mace.workflow.planner import _plan_kinds
    path = tmp_path / "x.cif"
    for name in ("NaCl", "BN", "H2"):
        path.write_text(cif(name), encoding="utf-8")
        assert _plan_kinds([path]) == [STRUCTURES[name][2]]


def test_the_mcp_server_lists_the_orderings_of_the_file_as_it_is(tmp_path):
    from test_mcp_codes import Client, _base_env, _ok
    root = tmp_path / "root"
    root.mkdir()
    server = Client(root, "--transport", "builtin", env=_base_env(tmp_path))
    try:
        server.initialize()

        def orderings(file_name, name):
            (root / file_name).write_text(cif(name), encoding="utf-8")
            got = _ok(server.call("magnetic_orderings", {"structure": file_name, "order": "antiferromagnetic",
                                                         "cell": "2x"}))
            return got["parent"], [(o["id"], o["up"], o["down"], o["symmetry"]) for o in got["orderings"]]

        for name in ("NiO", "MnO-sheet", "NiO"):
            assert orderings("x.cif", name) == orderings(f"{name}.cif", name)
    finally:
        server.close()


# ---------------------------------------------------------------- mace convert: replaced while a question is open

PROMPT = re.compile(r"[:?>\])] ?$")


def replaced(tmp_path, first, second, *flags, answers=None, others=None, after="", text=None):
    """``mace convert`` in a folder with ``x.cif``; the file becomes ``second`` when the first question is on the
    screen (``after``: the first one after this text). ``text``: {name: its CIF}, for a structure not in STRUCTURES.
    ``answers``: {a piece of a question: the answer}, Enter to every other one. (process status, what it printed,
    folder)."""
    text = dict({name: cif(name) for name in STRUCTURES}, **(text or {}))
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "x.cif").write_text(text[first], encoding="utf-8")
    for other in others or ():
        (folder / f"{other}.cif").write_text(cif(other), encoding="utf-8")
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([sys.executable, str(MACE_CLI), "--no-banner", "convert", *flags], cwd=str(folder), env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    said, seen, swapped, end = b"", 0, False, time.monotonic() + 240
    try:
        while time.monotonic() < end:
            piece = os.read(proc.stdout.fileno(), 65536)
            if not piece:
                break
            said += piece
            tail = said[seen:].decode("utf-8", "replace").rsplit("\n", 1)[-1]
            if not PROMPT.search(tail) or select.select([proc.stdout], [], [], 0.3)[0]:
                continue                    # not a question, or the rest of its line is still coming
            seen = len(said)
            if not swapped and after.encode() in said:
                (folder / "x.cif").write_text(text[second], encoding="utf-8")
                swapped = True
            reply = next((a for q, a in (answers or {}).items() if q in tail), "")
            try:
                proc.stdin.write(reply.encode() + b"\n")
                proc.stdin.flush()
            except BrokenPipeError:
                break
        proc.stdin.close()
        status = proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
    assert swapped, said.decode()
    return status, re.sub(r"\s+", " ", said.decode("utf-8", "replace")), folder


CUSTOM = {"use these default settings": "n"}


@pytest.mark.parametrize("first, second", [("BN-a", "graphene-a"), ("NaCl", "MgO")])
def test_a_cif_replaced_during_the_questions_is_the_one_converted(tmp_path, first, second):
    status, said, folder = replaced(tmp_path, first, second)
    assert status == 0, said
    assert read_deck(only_deck(folder)) == of(second)
    assert "changed while the questions were open" not in said


FREQ = {"Select calculation type": "3"}
STATES = '[{"atom": 1, "shell_charges": [2, 8, 0]}]'


@pytest.mark.parametrize("first, second, flags, answers, why", [
    ("NaCl", "MgO", (), {"Keep some atoms fixed": "y", "Fixed atoms (": "1"},
     "the atom numbers given are those of the file as it was"),
    ("NaCl", "MgO", ("--site-states", STATES), {}, "the atom numbers given are those of the file as it was"),
    ("NaCl", "MgO", ("--dimensionality", "3", "--site-states", STATES), {},
     "the atom numbers given are those of the file as it was"),
    ("BN", "graphene", ("--layer-group", "78"), {}, "layer group 78 was given for the file as it was"),
    ("chain-H", "chain-F", ("--rod-group", "2"), {}, "rod group 2 was given for the file as it was"),
    ("H2O", "H2S", (), {"Symmetry of the molecule": "3", "Point group number": "15"},
     "point group 15 was given for the file as it was"),
    ("H2O", "H2S", (), dict(FREQ, **{"Select type (1-2)": "2", "atom number) of H/D": "2"}),
     "the atom numbers given are those of the file as it was"),
    ("chain-H", "chain-F", (), dict(FREQ, **{
        "Select type (1-2)": "2", "atom number) of H/D": "3", "isotope effects": "y", "Atom label for": "4"}),
     "the atom numbers given are those of the file as it was"),
    ("H2O", "H2S", (), dict(FREQ, **{"Configure advanced frequency": "y", "anharmonic corrections": "y",
                                     "Select method (1-4)": "2", "Number of modes": "1", "Mode number 1": "7"}),
     "the mode numbers given are those of the file as it was"),
    ("NaCl", "MgO", (), dict(FREQ, **{"Select template (1-8)": "8", "Select mode (1-2)": "2", "polar material": "y",
                                      "Tensor values": "2.38 0 0 0 2.38 0 0 0 2.38"}),
     "the dielectric tensor given is for the file as it was"),
    ("NaCl", "BN", (), dict(FREQ, **{"Select template (1-8)": "8", "Select mode (1-2)": "1",
                                     "Configure advanced frequency": "y", "anharmonic corrections": "y",
                                     "Select method (1-4)": "2", "Number of modes": "1", "Mode number 1": "7"}), None),
], ids=["fixed atoms", "site states", "typed kind", "layer group", "rod group", "point group", "ANHARM", "isotopes",
        "ANHAPES modes", "WANG tensor", "ANHAPES modes, another kind"])
def test_an_answer_about_the_old_file_refuses_another_one_of_its_kind(tmp_path, first, second, flags, answers, why):
    status, said, folder = replaced(tmp_path, first, second, *flags, answers=dict(CUSTOM, **answers))
    if why is None:
        assert "is now a 2D slab, and the mode numbers given are those of the file as it was. No deck" in said
    else:
        assert (f"x.cif changed while the questions were open, and {why}. No deck was written for it: run mace "
                f"convert again.") in said, said[-3000:]
    assert status != 0 and not list(folder.glob("*.d12"))


@pytest.mark.parametrize("flags, answers, what", [
    ((), {"-point mesh": "6 6 6"}, "the k-point mesh"),
    (("--atomspin", "O5=1"), {}, "the starting spins by site label"),
    ((), dict(FREQ, **{"Select template (1-8)": "7"}), "the phonon supercell"),
    (("--spinlock", "8"), {}, "the spin lock (SPINLOCK)"), (("--net-charge", "1"), {}, "the net charge"),
], ids=["mesh", "spins", "supercell", "spinlock", "charge"])
def test_an_answer_that_may_not_suit_the_new_file_is_used_with_one_warning(tmp_path, flags, answers, what):
    first, second = ("NiO", "MnO")          # O5 is the first oxygen of both
    status, said, folder = replaced(tmp_path, first, second, *flags, answers=dict(CUSTOM, **answers))
    assert said.count("x.cif changed while the questions were open") == 1, said[-3000:]
    assert f"x.cif changed while the questions were open; its deck uses {what} chosen for the file as it was." in said
    assert status == 0 and read_deck(only_deck(folder)) == of(second)


@pytest.mark.parametrize("answers, refused, kept", [
    ({"calculation_type": "FREQ", "frequency_settings": {"scelphono": [2, 2, 2]}}, False, ["the phonon supercell"]),
    ({"calculation_type": "FREQ", "frequency_settings": {"freq_mode": "ANHARM", "anharm_settings": {"h_atom": 2}}},
     True, []),
    ({"calculation_type": "OPT", "frequency_settings": {"scelphono": [2, 2, 2]}}, False, []),
    ({"calculation_type": "FREQ", "frequency_settings": {"bands": {"path": ["G X", "X W"], "auto_path": False}}},
     False, ["the phonon band path"]),
    ({"calculation_type": "FREQ", "frequency_settings": {"bands": {"path": "AUTO", "auto_path": True}}}, False, []),
    ({"cif_setting": "origin1"}, True, []), ({"spinlock": 0, "net_charge": None}, False, []),
    ({"rod_group": 2}, False, []), ({"layer_group": 78}, False, []), ({"low_dim_symmetry": "AUTO"}, False, []),
    ({"atomspin": {"Ni": 1}}, False, []), ({"atomspin": {"Ni1": 1}}, False, ["the starting spins by site label"]),
    ({"k_points_for_all_files": "auto"}, False, [])])
def test_which_answers_belong_to_the_file_as_it_was(answers, refused, kept):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    why, used = C._old_answers(answers, "CRYSTAL")
    assert (bool(why), used) == (refused, kept)


@pytest.mark.parametrize("answers, new, why", [
    ({"calculation_type": "OPT", "optimization_type": "CVOLOPT", "optimization_settings": {"type": "CVOLOPT"}},
     "SLAB", "constant volume"),
    ({"calculation_type": "OPT", "optimization_settings": {"type": "CELLONLY"}}, "MOLECULE", "a molecule has none"),
    ({"calculation_type": "OPT", "optimization_settings": {"type": "CELLONLY"}}, "SLAB", None),
    ({"calculation_type": "OPT", "optimization_settings": {"type": "FULLOPTG"}}, "MOLECULE", None),
    ({"calculation_type": "OPT", "optimization_settings": {"type": "FULLOPTG", "fixed_atoms": [1]}}, "SLAB",
     "atom numbers"),
    ({"calculation_type": "FREQ", "frequency_settings": {"scelphono": [2, 2, 2]}}, "SLAB", "phonon supercell"),
    ({"cif_setting": "cab"}, "SLAB", "setting cab"), ({"layer_group": 78}, "SLAB", None)])
def test_which_answers_do_not_apply_to_another_kind(answers, new, why):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    got = C.answers_refusal(answers, "CRYSTAL", new)
    assert got is None if why is None else why in got


def test_the_kind_follows_the_file_unless_it_was_typed_against_it(tmp_path):
    from mace.codes.crystal.d12 import NewCifToD12 as C
    path = tmp_path / "x.cif"
    path.write_text(cif("NaCl"), encoding="utf-8")
    asked = C.asked_of(str(tmp_path), None, C.detected_kinds(str(tmp_path)))
    (key,) = asked
    path.write_text(cif("BN"), encoding="utf-8")
    assert C.kind_change(key, {}, asked) == C.kind_change(key, {"dimensionality": "CRYSTAL"}, asked) == (
        "CRYSTAL", "SLAB")
    assert C.kind_change(key, {"dimensionality": "POLYMER"}, asked) is None
    asked = C.asked_of(str(tmp_path), None, C.detected_kinds(str(tmp_path)))
    path.write_text("no CIF", encoding="utf-8")         # its own error comes at its deck
    assert C.kind_change(key, {}, asked) is None


def test_a_group_named_by_its_number_belongs_to_the_file_as_it_was():
    from mace.codes.crystal.d12 import NewCifToD12 as C
    for key, kind in (("layer_group", "SLAB"), ("rod_group", "POLYMER"), ("point_group", "MOLECULE")):
        assert C._old_answers({key: 1}, kind) == (None, [])         # group 1 lists every atom: it fits any file
        assert C._old_answers({key: 2}, kind)[0] == f"{key.replace('_', ' ')} 2 was given for the file as it was"


@pytest.mark.parametrize("flags, why", [
    (("--magnetic-pick", "AFM-1"), "the orderings were picked from the list of the file as it was"),
    (("--magnetic-pick", "all", "--magnetic-moment", "1=2"), "the atom numbers given are those of the file as it was"),
], ids=["pick", "moment"])
def test_orderings_picked_for_the_old_file_are_not_written_for_another(tmp_path, flags, why):
    status, said, folder = replaced(tmp_path, "NiO", "MnO", "--magnetic-order", "antiferromagnetic",
                                    "--magnetic-cell", "2x", *flags)
    assert status == 2 and why in said, said[-3000:]
    assert not list(folder.rglob("*.d12"))


@pytest.mark.parametrize("site", ["O5", "O"])
def test_moments_by_site_label_are_used_for_another_file_with_a_warning(tmp_path, site):
    status, said, folder = replaced(tmp_path, "NiO", "MnO", "--magnetic-order", "ferromagnetic",
                                    "--magnetic-moment", f"{site}=1")
    assert status == 0, said[-3000:]
    assert said.count("x.cif changed while the questions were open; its decks use the moments by site label you gave "
                      "for the file as it was.") == (site == "O5")
    (deck,) = folder.rglob("*.d12")
    assert read_deck(deck.read_text(encoding="utf-8")) == of("MnO")


def _diamond(a, x):
    """Diamond in space group 227 without its operators and without its origin: x = 0 is a site of origin choice 1,
    1/8 of origin choice 2."""
    return (cif("NaCl").split("_symmetry_space")[0].replace("5.64", str(a))
            + "_symmetry_space_group_name_H-M 'F d -3 m'\n_symmetry_Int_Tables_number 227\nloop_\n_atom_site_label\n"
              f"_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nC1 {x} {x} {x}\n")


@pytest.mark.parametrize("flags, answers", [
    (("--cif-setting", "origin1"), {}),
    ((), {"Use these default symmetry": "n", "Setting the CIF": "origin1"})], ids=["flag", "question"])
def test_the_setting_of_the_old_file_is_not_that_of_another(tmp_path, flags, answers):
    """1/8 read in origin choice 1 is a site of 16 atoms, not diamond's 8: the setting refuses the new file."""
    text = {"one": _diamond(3.567, 0), "two": _diamond(3.567, .125)}
    status, said, folder = replaced(tmp_path, "one", "two", *flags, answers=dict(CUSTOM, **answers), text=text)
    assert "and the setting origin1 given is for the file as it was. No deck was written" in said, said[-3000:]
    assert status != 0 and not list(folder.glob("*.d12"))


@pytest.mark.parametrize("answers", [{}, {"-point mesh": "9 9 1"}], ids=["setting", "mesh"])
def test_a_file_that_did_not_change_is_never_said_to_have_changed(tmp_path, answers):
    """The setting typed at a question reads this file (Pmma, 12 Å along c) as another kind than the detection
    before the questions did: the file is the same all the same."""
    text = {"one": ("data_x\n" + "".join(f"_cell_{k} {v}\n" for k, v in zip(
        ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"), (3.2, 3.2, 12, 90, 90, 90)))
        + "_symmetry_space_group_name_H-M 'P m m a'\n_symmetry_Int_Tables_number 51\nloop_\n_atom_site_label\n"
          "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nC1 0 0 0\nC2 .25 .5 0\n")}
    _, said, _ = replaced(tmp_path, "one", "one", text=text, answers=dict(
        CUSTOM, **{"Use these default symmetry": "n", "Setting the CIF": "bca"}, **answers))
    assert "changed while" not in said, said[-3000:]


def test_a_file_without_the_site_of_a_spin_does_not_stop_the_others(tmp_path):
    status, said, folder = replaced(tmp_path, "NiO", "MgO", "--atomspin", "Ni=1", others=["NiO"], answers=CUSTOM)
    assert status == 0 and "x.cif: 'atomspin': the structure has no Ni" in said, said[-3000:]
    assert read_deck(only_deck(folder)) == of("NiO")


def test_a_file_replaced_at_its_own_question_is_said_to_be_the_old_one(tmp_path):
    status, said, folder = replaced(tmp_path, "NaCl", "MgO", after="spglib detected")
    assert status == 0 and read_deck(only_deck(folder)) == of("NaCl"), said[-3000:]
    assert "x.cif changed while its own questions were open; its deck is written for the file as it was." in said


@pytest.mark.parametrize("answers, second, line", [
    ({"-point mesh": "6 6 6"}, "MgO", "its deck uses the k-point mesh chosen for the file as it was."),
    ({"Target pressure": "5"}, "BN", "a target pressure is for a 3D crystal only. No deck was written")],
    ids=["warning", "refusal"])
def test_the_preview_says_what_the_run_would_say(tmp_path, answers, second, line):
    status, said, folder = replaced(tmp_path, "NaCl", second, "--preview", answers=dict(CUSTOM, **answers))
    assert status == 0 and line in said, said[-3000:]
    assert ("Would write:" in said) == (second == "MgO") and not list(folder.glob("*.d12"))


@pytest.mark.parametrize("answers", [None, CUSTOM], ids=["defaults", "custom"])
def test_a_cif_that_became_a_slab_is_written_as_a_slab_with_one_warning(tmp_path, answers):
    status, said, folder = replaced(tmp_path, "NaCl", "BN", answers=answers)
    assert status == 0, said
    assert read_deck(only_deck(folder)) == of("BN")
    assert said.count("x.cif changed while the questions were open: it was a 3D crystal and is now a 2D slab; its "
                      "deck is written for the file as it is now, with your answers.") == 1


@pytest.mark.parametrize("first, second, answers, why", [
    ("NaCl", "BN", {"Target pressure": "5"}, "a target pressure is for a 3D crystal only"),
    ("BN", "NaCl", {"-point mesh": "6 6 1"}, "the k-point mesh was given for a 2D slab"),
    ("H2", "NaCl", {}, "the symmetry was chosen for a 0D molecule")], ids=["pressure", "mesh", "point group"])
def test_an_answer_that_does_not_apply_refuses_that_file_alone(tmp_path, first, second, answers, why):
    status, said, folder = replaced(tmp_path, first, second, answers=dict(CUSTOM, **answers))
    assert why in said and "No deck was written for it: run mace convert again." in said, said[-3000:]
    assert "changed while the questions were open" in said
    assert status != 0 and not list(folder.glob("*.d12"))


def test_the_other_files_of_the_folder_are_still_written(tmp_path):
    status, said, folder = replaced(tmp_path, "NaCl", "BN", others=["MgO"],
                                    answers=dict(CUSTOM, **{"Target pressure": "5"}))
    assert status == 0 and "x.cif changed while the questions were open" in said, said[-3000:]
    text = only_deck(folder)
    assert read_deck(text) == of("MgO") and "EXTPRESS" in text


def test_a_kind_typed_against_the_file_stays_typed(tmp_path):
    status, said, folder = replaced(tmp_path, "NaCl", "BN", "--dimensionality", "3")
    assert status == 0 and "changed while" not in said, said[-3000:]
    assert read_deck(only_deck(folder)) == ("CRYSTAL", of("BN")[1])


def test_magnetic_orderings_are_not_written_for_another_kind(tmp_path):
    status, said, folder = replaced(tmp_path, "NiO", "MnO-sheet", "--magnetic-order", "antiferromagnetic",
                                    "--magnetic-cell", "2x", "--magnetic-pick", "all")
    assert status == 2, said[-3000:]
    assert "the magnetic order was set for the file as it was. Run mace convert again." in said
    assert not list(folder.rglob("*.d12"))


@pytest.mark.parametrize("answers, status, line", [
    ({"-point mesh": "6 6 6"}, 0, "its deck uses the k-point mesh chosen for the file as it was."),
    ({"Keep some atoms fixed": "y", "Fixed atoms (": "1"}, 2,
     "the atom numbers given are those of the file as it was")], ids=["mesh", "fixed atoms"])
def test_the_other_answers_count_with_an_order_set_too(tmp_path, answers, status, line):
    got, said, folder = replaced(tmp_path, "NiO", "MnO", "--magnetic-order", "ferromagnetic",
                                 answers=dict(CUSTOM, **answers))
    assert got == status and line in said, said[-3000:]
    assert len(list(folder.rglob("*.d12"))) == (status == 0)


def test_a_file_replaced_at_the_folders_last_question_writes_nothing(tmp_path, monkeypatch, options):
    from mace.magnetic import crystal, study
    files = []
    for name in ("NiO", "MnO-sheet"):
        files.append(tmp_path / f"{name}.cif")
        files[-1].write_text(cif(name), encoding="utf-8")

    def yes(plan):
        shutil.copyfile(files[1], files[0])
        return True
    monkeypatch.setattr(crystal, "_confirm", yes)
    with pytest.raises(study.Refused, match="NiO.cif changed while the question was open"):
        crystal.convert_folder(files, study.Request(order="ferromagnetic"), options, tmp_path / "out",
                               interactive=True, list_only=False)
    assert not list(tmp_path.rglob("*.d12"))
