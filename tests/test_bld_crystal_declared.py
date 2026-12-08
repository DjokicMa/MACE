"""Reduce Symmetry on an open document: the editor session's declared group (``EditSession.declared``,
``op_declare_group``; ``mace/gui/editor.py``), no browser.

Expected values come from this file's own loops (every operation of a group applied to every atom, ``images_found``
and ``orbit_count`` as in ``test_bld_crystal.py``) or from rock salt's cell by hand. ``BASE_FINGERPRINT`` is the same
recorded sequence of edits run on the tree before the declaration existed (the merge of the two Builder heads this
work stacks on), so a document that never declares a group is checked to save, set up and snapshot as it did.
"""
import hashlib
import json
import types

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("spglib")

from mace.builder import crystal as C  # noqa: E402
from mace.gui import editor  # noqa: E402

ROCK_SALT = ((5.64, 5.64, 5.64, 90, 90, 90), [{"element": "Na", "frac": [0, 0, 0]},
                                               {"element": "Cl", "frac": [0.5, 0.5, 0.5]}])


def salt_session(**kw):
    atoms = editor.new_cell(*ROCK_SALT, spacegroup=225)
    return editor.EditSession(atoms, "rocksalt", **kw)


def images_found(frac, numbers, rotations, translations, tol=1e-4):
    frac = np.asarray(frac, float) % 1.0
    for r, t in zip(rotations, translations):
        for i, p in enumerate(frac):
            q = (np.asarray(r) @ p + np.asarray(t)) % 1.0
            d = (frac - q + 0.5) % 1.0 - 0.5
            if not any(np.all(np.abs(d[j]) < tol) and numbers[j] == numbers[i] for j in range(len(frac))):
                return False
    return True


def orbit_of(i, frac, numbers, rotations, translations, tol=1e-4):
    """This file's own loop: the atoms an atom's images land on."""
    frac = np.asarray(frac, float) % 1.0
    out = set()
    for r, t in zip(rotations, translations):
        q = (np.asarray(r) @ frac[i] + np.asarray(t)) % 1.0
        for j in range(len(frac)):
            d = (frac[j] - q + 0.5) % 1.0 - 0.5
            if np.all(np.abs(d) < tol) and numbers[j] == numbers[i]:
                out.add(j)
    return out


def atom_rows(text):
    return [ln for ln in text[text.index("_atom_site_occupancy"):].splitlines()[1:] if ln.strip()]


def read_cif(text, tmp_path):
    import ase.io
    p = tmp_path / "back.cif"
    p.write_text(text)
    return ase.io.read(str(p), format="cif")


def same_atoms(a, b, tol=1e-4):
    if len(a) != len(b):
        return False
    fa, fb = a.get_scaled_positions(wrap=True), b.get_scaled_positions(wrap=True)
    used = set()
    for i in range(len(b)):
        d = (fa - fb[i] + 0.5) % 1.0 - 0.5
        dist = np.linalg.norm(d @ a.cell.array, axis=1)
        dist[[j for j in range(len(a)) if a.numbers[j] != b.numbers[i] or j in used]] = np.inf
        j = int(np.argmin(dist))
        if dist[j] > tol:
            return False
        used.add(j)
    return True


def p4mmm():
    g = C.group(123, 1)
    return g.rotations, g.translations


# --- the declaration --------------------------------------------------------------------------------------------------

def test_declare_a_subgroup_is_one_step_and_writes_it(tmp_path):
    s = salt_session()
    p1_before = s.cif_text("p1")
    n_hist = len(s.history)
    p = s.apply("declare_group", {"number": 123})
    assert len(s.history) == n_hist + 1
    assert p["declared"] == {"number": 123, "setting": 1, "symbol": "P4/mmm"}
    text = s.cif_text("symmetrized")
    assert "_symmetry_Int_Tables_number 123" in text and len(atom_rows(text)) == 6
    # 6 = rock salt's orbits under P4/mmm by this file's loop: Na and Cl each on 0,0,0-type, ½,½,0-type and the pair
    frac, nums = s.atoms.get_scaled_positions(), s.atoms.numbers
    assert len({frozenset(orbit_of(i, frac, nums, *p4mmm())) for i in range(len(nums))}) == 6
    assert same_atoms(read_cif(text, tmp_path), s.atoms)
    assert s.cif_text("p1") == p1_before
    s.apply("undo", {})
    assert s.declared is None and "declared" not in s.payload()
    s.apply("redo", {})
    assert s.declared["number"] == 123


def test_locked_editing_follows_the_declared_orbits():
    s = salt_session()
    s.apply("declare_group", {"number": 123})
    s.apply("set_locked", {"locked": True}, record=False)
    assert len(s.ops[0]) == len(C.group(123, 1).rotations) == 16
    frac, nums = s.atoms.get_scaled_positions(), s.atoms.numbers
    na = int(np.flatnonzero(nums == 11)[0])
    expect = orbit_of(na, frac, nums, *p4mmm())                 # P4/mmm: the atom alone (Fm-3m: all 4 Na)
    assert len(expect) < len(orbit_of(na, frac, nums, C.group(225).rotations, C.group(225).translations))
    p = s.apply("replace", {"indices": [na], "element": "K"})
    assert set(np.flatnonzero(s.atoms.numbers == 19).tolist()) == expect
    assert p["declared"]["number"] == 123                       # the replaced orbit keeps P4/mmm


def test_a_p1_edit_that_breaks_the_group_clears_it_in_the_same_step():
    s = salt_session()
    s.apply("declare_group", {"number": 123})
    n_hist = len(s.history)
    p = s.apply("move", {"indices": [0], "frac_delta": [0.01, 0, 0]})
    assert len(s.history) == n_hist + 1 and s.declared is None and "declared" not in p
    assert p["op_summary"].endswith("; the declared group P4/mmm no longer fits and was cleared")
    s.apply("undo", {})
    assert s.declared["number"] == 123 and np.allclose(s.atoms.get_scaled_positions()[0], 0)


def test_refusals_p1_and_the_primitive_cell():
    s = salt_session()
    with pytest.raises(editor.EditError) as exc:
        s.apply("declare_group", {"number": 139})
    assert str(exc.value) == "I4/mmm (No. 139, setting 1) is not a subgroup here in this cell; choose one from the list"
    assert s.declared is None and not s.history
    s.apply("set_locked", {"locked": True}, record=False)
    p = s.apply("declare_group", {"number": 1})
    assert p["declared"] == {"number": 1, "setting": 1, "symbol": "P1"} and p["locked"] is False and s.ops is None
    assert s.cif_text("symmetrized") == s.cif_text("p1")        # P1 declared: every atom
    s.apply("undo", {})
    s.apply("redo", {})
    assert s.locked is False and s.declared["number"] == 1
    t = salt_session()
    n_hist = len(t.history)
    p = t.apply("declare_group", {"number": 166, "setting": 2, "cell": "primitive"})
    assert len(t.atoms) == 2 and len(t.history) == n_hist + 1 and p["declared"]["symbol"] == "R-3m"
    # the group the structure has clears a declaration
    u = salt_session()
    u.apply("declare_group", {"number": 123})
    assert u.apply("declare_group", {"number": 225})["op_summary"].endswith("no group declared")
    assert u.declared is None


# --- a document that never declares (byte for byte as before) ---------------------------------------------------------

#: the keys of an undo snapshot before the declaration existed
BASE_STATE_KEYS = ["cell", "extra", "info", "locked", "numbers", "ops", "pbc", "positions", "symprec"]
#: ``fingerprint()`` on the tree without the declaration (the merge this work stacks on), recorded once; re-recorded
#: when the step payloads gained six ``symmetry`` keys (axes, crystal_reads_as, origin_choice, setting, settings,
#: type_symbol; the seven CIFs byte-identical), so the fingerprint keeps covering them (F456-193)
BASE_FINGERPRINT = "0172c1679ad885d7c22e78f9e39fd073d935d00a4a2c472161f48394f4d97a31"
VOLATILE = ("session", "rev", "history", "ops_key", "label")


def fingerprint():
    """A recorded sequence of edits on rock salt without a declaration: every payload (less the per-session and
    per-process counters), both CIFs after each step, and the snapshot keys, hashed."""
    s = salt_session()
    seq = [("set_locked", {"locked": True}, False), ("replace", {"indices": [0], "element": "K"}, True),
           ("set_locked", {"locked": False}, False), ("move", {"indices": [1], "frac_delta": [0.02, 0, 0]}, True),
           ("supercell", {"n": [1, 1, 2]}, True), ("undo", {}, True), ("transform", {"kind": "primitive"}, True)]
    h = hashlib.sha256()
    for op, args, record in seq:
        p = s.apply(op, args, record=record)
        p = {k: v for k, v in p.items() if k not in VOLATILE}
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(s.cif_text("p1").encode())
        try:
            h.update(s.cif_text("symmetrized").encode())
        except editor.EditError as exc:
            h.update(str(exc).encode())
    return h.hexdigest(), sorted(s._state())


def test_a_document_without_a_declaration_is_unchanged():
    digest, keys = fingerprint()
    assert [k for k in keys if k != "declared"] == BASE_STATE_KEYS
    assert digest == BASE_FINGERPRINT


def test_a_slab_cannot_declare():
    from ase.build import fcc111
    s = editor.EditSession(fcc111("Cu", (1, 1, 3), vacuum=5.0), "slab")
    with pytest.raises(editor.EditError, match="Reduce Symmetry needs a 3D crystal"):
        s.apply("declare_group", {"number": 1})


# --- Calculation Setup on the open document ---------------------------------------------------------------------------

def setup_cif(sess, **body):
    """The CIF Setup hands cif2d12 for a session (``server._setup_source``, the route's own function, in process)."""
    from mace.gui import server
    st = types.SimpleNamespace(sessions=editor.SessionStore())
    st.sessions.add(sess)
    mode, _, _, _, _, cif, _, _ = server._setup_source(st, {"source": {"session": sess.id}, **body})
    assert mode == "cif2d12"
    return cif.decode()


def test_setup_uses_the_declared_group():
    s = salt_session()
    before = setup_cif(s)
    assert before == s.cif_text("p1")                          # undeclared: the P1 CIF, as before
    s.apply("declare_group", {"number": 123})
    text = setup_cif(s)
    assert "_symmetry_Int_Tables_number 123" in text and len(atom_rows(text)) == 6
    assert setup_cif(s, cif_mode="p1") == before               # an explicit cif_mode still wins
    s.apply("declare_group", {"number": 1})
    assert setup_cif(s) == before                               # P1 declared: a P1 deck, as before


# --- a subgroup that needs another cell (the op's matrix and shift) ---------------------------------------------------

def reduce_answer(sess, values):
    """The kind's answer for the session's structure (what the Reduce Symmetry panel's preview returns)."""
    from mace import builder
    from mace.core.structure import Structure
    reg = builder.default_registry()
    src = Structure.from_ase(sess.atoms, pbc=(True, True, True))
    return reg.run(reg.get("crystal.reduce"), source=src, values=values)


def test_declare_with_a_change_of_cell_is_one_step(tmp_path):
    """Rock salt → I4/mmm: half the cell, so 8 atoms become 4 (the determinant ½ of the transformation PyXtal
    1.1.5's ``t_subgroup.json`` lists for 225 → 139; ``tests/test_bld_crystal_subgroups.py`` cites the file)."""
    s = salt_session()
    cell0, pos0 = s.atoms.cell.array.copy(), s.atoms.positions.copy()
    info = reduce_answer(s, {"reduce.group": "139"}).info
    ch = info["cell_change"]
    n_hist = len(s.history)
    p = s.apply("declare_group", {"number": 139, "setting": info["setting"], "cell": "keep",
                                  "matrix": ch["matrix"], "shift": ch["shift"]})
    assert len(s.history) == n_hist + 1 and len(s.atoms) == 4
    assert p["declared"] == {"number": 139, "setting": 1, "symbol": "I4/mmm"}
    assert p["op_summary"].startswith("new cell (8 -> 4 atoms), described in I4/mmm (No. 139): 2 sites")
    # the cell a/√2, a/√2, a, its vectors the old ones recombined (nothing rotated)
    assert np.allclose(sorted(np.linalg.norm(s.atoms.cell.array, axis=1)), [5.64 / 2 ** 0.5] * 2 + [5.64])
    assert np.allclose(s.atoms.cell.array @ np.linalg.inv(cell0) * 2, np.rint(s.atoms.cell.array @ np.linalg.inv(cell0) * 2))
    text = s.cif_text("symmetrized")
    assert "_symmetry_Int_Tables_number 139" in text and len(atom_rows(text)) == 2
    back = read_cif(text, tmp_path)
    assert len(back) == 4 and same_atoms(back, s.atoms)
    assert "_symmetry_Int_Tables_number 139" in setup_cif(s)
    s.apply("undo", {})
    assert len(s.atoms) == 8 and s.declared is None and "declared" not in s.payload()
    assert np.allclose(s.atoms.cell.array, cell0) and np.allclose(s.atoms.positions, pos0)
    s.apply("redo", {})
    assert len(s.atoms) == 4 and s.declared["number"] == 139


def test_a_wrong_matrix_is_refused_and_changes_nothing():
    s = salt_session()
    rev, pos0, cell0 = s.rev, s.atoms.positions.copy(), s.atoms.cell.array.copy()
    r6 = "I4/mmm (No. 139, setting 1) is not a subgroup here in this cell; choose one from the list"
    # the identity: rock salt stays in its cell, where I4/mmm is no row
    with pytest.raises(editor.EditError) as exc:
        s.apply("declare_group", {"number": 139, "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "shift": [0, 0, 0]})
    assert str(exc.value) == r6
    # a cell whose vectors are no translations of the structure (a third of the cell along a)
    with pytest.raises(editor.EditError) as exc:
        s.apply("declare_group", {"number": 139, "matrix": [[3, 0, 0], [0, 1, 0], [0, 0, 1]], "shift": [0, 0, 0]})
    assert str(exc.value) == C.R_CRY_7.format(symbol="I4/mmm", n=139, tol=s.symprec)
    for bad in ("x", [[1, 0], [0, 1]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]]):
        with pytest.raises(editor.EditError):
            s.apply("declare_group", {"number": 139, "matrix": bad, "shift": [0, 0, 0]})
    # a doubled cell that is a real cell of the structure, where the group is still no row
    with pytest.raises(editor.EditError) as exc:
        s.apply("declare_group", {"number": 139, "matrix": [[0.5, 0, 0], [0, 1, 0], [0, 0, 1]], "shift": [0, 0, 0]})
    assert str(exc.value) == r6
    assert s.rev == rev and not s.history and s.declared is None and len(s.atoms) == 8
    assert np.array_equal(s.atoms.positions, pos0) and np.array_equal(s.atoms.cell.array, cell0)


def test_a_change_after_the_primitive_cell():
    """Primitive first, then Fm-3m's own cell again: 2 atoms, then 8 (four lattice points per F cell), one step."""
    s = salt_session()
    info = reduce_answer(s, {"reduce.cell": "primitive", "reduce.group": "225"}).info
    ch = info["cell_change"]
    n_hist = len(s.history)
    p = s.apply("declare_group", {"number": 225, "setting": 1, "cell": "primitive", "matrix": ch["matrix"],
                                  "shift": ch["shift"]})
    assert len(s.history) == n_hist + 1 and len(s.atoms) == 8
    assert s.declared is None and p["op_summary"].endswith("no group declared")     # the group it has
    assert np.allclose(sorted(np.linalg.norm(s.atoms.cell.array, axis=1)), [5.64] * 3)


def test_declare_in_a_document_already_in_the_subgroups_cell():
    """New tab: the new document is already in I4/mmm's cell; its first step declares the group with the identity
    as the change, and the declaration holds (in that cell spglib's operations are I4/mmm's although the structure
    is Fm-3m, so the group is not "the group it has")."""
    from ase import Atoms
    s = salt_session()
    built = reduce_answer(s, {"reduce.group": "139"}).structure
    t = editor.EditSession(Atoms(numbers=list(built.numbers), positions=np.array(built.positions),
                                 cell=np.array(built.lattice), pbc=True), "rocksalt_reduce")
    p = t.apply("declare_group", {"number": 139, "setting": 1, "cell": "keep",
                                  "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "shift": [0, 0, 0]})
    assert p["declared"] == {"number": 139, "setting": 1, "symbol": "I4/mmm"} and len(t.atoms) == 4
    assert "_symmetry_Int_Tables_number 139" in t.cif_text("symmetrized")


# --- a repeat before the declaration -------------------------------------------------------------------------------

CSCL = ((4.12, 4.12, 4.12, 90, 90, 90), [{"element": "Cs", "frac": [0, 0, 0]}, {"element": "Cl", "frac": [0.5, 0.5, 0.5]}])
TWICE = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def cscl_session():
    return editor.EditSession(editor.new_cell(*CSCL, spacegroup=221), "cscl")


def test_a_repeat_then_a_group_of_the_repeated_cell_is_one_step(tmp_path):
    """A primitive Pm-3m cell repeated 2 × 2 × 2 (2 · 8 = 16 atoms), then Fm-3m, a subgroup that the repeated cell
    lists and the cell itself does not (PyXtal 1.1.5's ``k_subgroup.json`` lists 225 twice at index 2 under 221,
    both with the doubled cell; ``tests/test_bld_crystal_subgroups.py`` cites the file): one undo step."""
    s = cscl_session()
    cell0, pos0 = s.atoms.cell.array.copy(), s.atoms.positions.copy()
    with pytest.raises(editor.EditError):                   # without the repeat the cell has no Fm-3m
        s.apply("declare_group", {"number": 225})
    info = reduce_answer(s, {"reduce.repeat": TWICE, "reduce.group": "225"}).info
    assert info["repeat"] == TWICE and "cell_change" not in info
    n_hist = len(s.history)
    p = s.apply("declare_group", {"number": 225, "setting": info["setting"], "cell": "keep", "repeat": TWICE})
    assert len(s.history) == n_hist + 1 and len(s.atoms) == 16
    assert p["declared"] == {"number": 225, "setting": 1, "symbol": "Fm-3m"}
    assert p["op_summary"].startswith("2x2x2 supercell (2 -> 16 atoms), described in Fm-3m (No. 225): ")
    assert np.allclose(s.atoms.cell.array, 2 * cell0)
    text = s.cif_text("symmetrized")
    assert "_symmetry_Int_Tables_number 225" in text
    back = read_cif(text, tmp_path)
    assert len(back) == 16 and same_atoms(back, s.atoms)
    s.apply("undo", {})
    assert len(s.atoms) == 2 and s.declared is None and "declared" not in s.payload()
    assert np.allclose(s.atoms.cell.array, cell0) and np.allclose(s.atoms.positions, pos0)
    s.apply("redo", {})
    assert len(s.atoms) == 16 and s.declared["number"] == 225


def test_a_repeat_then_a_change_of_cell():
    """The repeat comes before the change of cell: the second Fm-3m of the doubled cell has its origin elsewhere
    (the k table's second entry is shifted by ½, ½, ½ of the small cell), so its row moves the origin."""
    s = cscl_session()
    info = reduce_answer(s, {"reduce.repeat": TWICE, "reduce.group": "225.2"}).info
    ch = info["cell_change"]
    assert ch["kind"] == "origin" and ch["atoms"] == [16, 16]
    p = s.apply("declare_group", {"number": 225, "setting": 1, "cell": "keep", "repeat": TWICE,
                                  "matrix": ch["matrix"], "shift": ch["shift"]})
    assert len(s.atoms) == 16 and p["declared"]["number"] == 225
    assert p["op_summary"].startswith("2x2x2 supercell (2 -> 16 atoms), new cell (16 -> 16 atoms), described in ")
    g = C.group(225)
    assert images_found(s.atoms.get_scaled_positions(), list(s.atoms.numbers), g.rotations, g.translations)
    s.apply("undo", {})
    assert len(s.atoms) == 2 and s.declared is None


def test_a_refusal_after_a_repeat_changes_nothing():
    s = cscl_session()
    rev, pos0, cell0 = s.rev, s.atoms.positions.copy(), s.atoms.cell.array.copy()
    # P6₃/mmc is no subgroup of a cubic group, in any cell
    with pytest.raises(editor.EditError) as exc:
        s.apply("declare_group", {"number": 194, "repeat": TWICE})
    assert str(exc.value) == "P6₃/mmc (No. 194, setting 1) is not a subgroup here in this cell; choose one from the list"
    for bad in ([[2, 0, 0], [0, 2, 0], [0, 0, 0]], [[1, 0], [0, 1]], "x"):
        with pytest.raises(editor.EditError):
            s.apply("declare_group", {"number": 225, "repeat": bad})
    assert s.rev == rev and not s.history and s.declared is None and len(s.atoms) == 2
    assert np.array_equal(s.atoms.positions, pos0) and np.array_equal(s.atoms.cell.array, cell0)
    # without the new argument the step is as it was
    p = s.apply("declare_group", {"number": 123})
    assert p["op_summary"].startswith("described in P4/mmm (No. 123): ") and len(s.atoms) == 2
