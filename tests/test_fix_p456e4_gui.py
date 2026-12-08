"""FIX-P456e4: GUI Save As writes chain, residue and atom names by the Builder's one rule (R456-D-7), and Reduce Symmetry
with a cell change keeps each atom's names and per-atom values, or says what it dropped (R456-D-8).

Sources of the expected values (VERIFY_RULES V2):
- the names' on-disk rule: BK110 ("" in memory, "." on disk) and REVIEW-P456-D D7: extended XYZ splits a row at
  whitespace, so a run of whitespace inside a name is one "_" (``mace/builder/bio.py`` ``_packed``, the rule
  ``store.py`` writes Builder results with); the expected names are written out by hand here;
- the cell change: Reduce Symmetry's own definition (``editor.op_declare_group``'s docstring: "new fractional
  coordinates = matrix · old + shift"), so atom i of the old cell is at matrix · (f_i + n) + shift in the new one for
  some whole n; each new atom's old atom is found here by that formula (numpy only), never by the code under test;
- the smaller cell (matrix diag(1, 1, 2) on a cell doubled along c): two old atoms, one cell apart, are one new atom.
The sessions are in-process (``editor.EditSession``, ``saving.save``, ``structures.read_structure``: the GUI's Save
As route and its Open), in a scratch HOME.
"""
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase", reason="the GUI's sessions are ASE structures")

LABELS = ["NA", "", "N A", "CL\tX"]
GROUPS = ["A:NA:1", "A:NA:1", "", "B:CL:2"]
#: by the rule above: "" stays "" (written "."), a whitespace run is one "_"
LABELS_BACK = ["NA", "", "N_A", "CL_X"]
GROUPS_BACK = ["A:NA:1", "A:NA:1", "", "B:CL:2"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    for var, sub in (("HOME", "home"), ("XDG_CONFIG_HOME", "xdg-config"), ("MACE_CONFIG_DIR", "mace-config"),
                     ("XDG_DATA_HOME", "xdg-data"), ("XDG_CACHE_HOME", "xdg-cache")):
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(var, str(tmp_path / sub))
    (tmp_path / "served").mkdir()
    return tmp_path / "served"


def _named():
    import ase
    from mace.gui import structures as S
    a = ase.Atoms("NaClNaCl", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [0, 0, .5]], cell=[4, 4, 8],
                  pbc=True)
    S.set_names(a, LABELS, GROUPS)
    a.set_initial_magnetic_moments([1.0, 2.0, 3.0, 4.0])
    return a


class _State:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel, must_exist=True):
        p = (self.root / str(rel)).resolve()
        if must_exist and not p.exists():
            raise FileNotFoundError(rel)
        return p

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


def _names(payload):
    r = payload["residues"]
    return [str(x) for x in r["labels"]], [r["groups"][k] if k >= 0 else "" for k in r["of"]]


def test_save_as_then_reopen_gives_the_builders_names(home):
    from mace.gui import editor, saving, structures
    name = "saved.xyz"                                        # Save As ▸ XYZ writes an extended XYZ (with the cell)
    sess = editor.EditSession(_named(), "named")
    saving.save(_State(home), sess, name, fmt="xyz")
    text = (home / name).read_text()
    rows = [line.split() for line in text.splitlines()[2:]]
    assert len({len(r) for r in rows}) == 1, rows      # one column per value: species, x, y, z, label, group, moment
    assert [r[4] for r in rows] == ["NA", ".", "N_A", "CL_X"] and [r[5] for r in rows] == ["A:NA:1", "A:NA:1", ".",
                                                                                             "B:CL:2"]
    got = structures.read_structure(home / name)
    assert _names(got) == (LABELS_BACK, GROUPS_BACK)


def test_the_builders_writer_and_save_as_write_the_same_names(home):
    from mace.builder import bio
    from mace.gui import editor, saving
    sess = editor.EditSession(_named(), "named")
    saving.save(_State(home), sess, "gui.xyz", fmt="xyz")
    a = bio.pack_names(_named())
    assert list(a.arrays["labels"]) == [r.split()[4] for r in (home / "gui.xyz").read_text().splitlines()[2:]]


def test_an_open_session_reads_a_builder_file_with_the_same_rule(home):
    import ase.io
    from mace.builder import bio
    from mace.gui import structures
    a = bio.pack_names(_named())
    ase.io.write(str(home / "built.extxyz"), a, format="extxyz")
    assert _names(structures.read_structure(home / "built.extxyz")) == (LABELS_BACK, GROUPS_BACK)


# --- R456-D-8 ------------------------------------------------------------------------------------------------------

def _old_of(old, new, matrix, shift):
    """For each new atom, the old atoms it is (numpy only): old atom i is at matrix · f_i + shift in the new cell's
    fractional coordinates, the same atom as new atom j when the two differ by a whole new-cell vector (the cases here
    have whole-number matrices, so every old-cell vector is one too)."""
    p = np.array(matrix, float)
    x_old = old.get_scaled_positions() @ p.T + np.asarray(shift, float)
    out = []
    for j, x in enumerate(new.get_scaled_positions()):
        d = x_old - x
        d = (d - np.rint(d)) @ new.cell.array
        out.append([i for i in np.flatnonzero(np.linalg.norm(d, axis=1) < 1e-3) if old.numbers[i] == new.numbers[j]])
    return out


def test_reduce_symmetry_with_a_shift_keeps_every_atoms_names_and_moments():
    from mace.gui import editor, structures
    old = _named()
    sess = editor.EditSession(old, "named")
    shift = [0.1, 0.0, 0.0]
    summary = sess.op_declare_group(1, shift=shift)[0]
    new = sess.atoms
    which = _old_of(old, new, np.eye(3), shift)
    assert all(len(h) == 1 for h in which), which
    assert list(new.arrays["labels"]) == [LABELS[h[0]] for h in which]
    assert list(new.arrays["groups"]) == [GROUPS[h[0]] for h in which]
    assert new.get_initial_magnetic_moments().tolist() == [[1.0, 2.0, 3.0, 4.0][h[0]] for h in which]
    assert "dropped" not in summary
    labels, groups = _names({"residues": structures.residues_of(new)})
    assert labels == [LABELS[h[0]] for h in which] and groups == [GROUPS[h[0]] for h in which]


def test_reduce_symmetry_to_a_smaller_cell_says_which_values_it_dropped():
    import ase
    from mace.gui import editor, structures as S
    # NaCl doubled along c: atoms 0-1 and 2-3 are one cell apart; their names differ, their moments do not
    a = ase.Atoms("NaClNaCl", scaled_positions=[[0, 0, 0], [.5, .5, .25], [0, 0, .5], [.5, .5, .75]],
                  cell=[4, 4, 8], pbc=True)
    S.set_names(a, ["NA1", "CL1", "NA2", "CL2"], ["A:X:1", "A:X:1", "A:X:2", "A:X:2"])
    a.set_initial_magnetic_moments([1.0, 0.0, 1.0, 0.0])
    sess = editor.EditSession(a, "doubled")
    matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 2]]
    summary = sess.op_declare_group(1, matrix=matrix)[0]
    new = sess.atoms
    assert len(new) == 2
    which = _old_of(a, new, matrix, [0, 0, 0])
    assert sorted(len(h) for h in which) == [2, 2]
    assert "labels" not in new.arrays and "groups" not in new.arrays
    assert new.get_initial_magnetic_moments().tolist() == [[1.0, 0.0, 1.0, 0.0][h[0]] for h in which]
    assert "atom and residue names dropped (atoms merged into one had different values)" in summary, summary


def test_a_session_without_names_is_unchanged():
    import ase
    from mace.gui import editor
    a = ase.Atoms("NaCl", scaled_positions=[[0, 0, 0], [.5, .5, .5]], cell=[4, 4, 4], pbc=True)
    sess = editor.EditSession(a, "plain")
    summary = sess.op_declare_group(1, shift=[0.1, 0, 0])[0]
    assert sorted(sess.atoms.arrays) == ["numbers", "positions"] and "dropped" not in summary
