"""UXR2-FIX6a row 4 (U6-EH-11): a CIF the GUI writes (Export, Save, Save As: ``saving.cif_names``) labels its atoms
as the screen does (S-53) and each ``_atom_site_label`` once, as the CIF dictionary asks (the label is the atom
loop's key). A label that occurs once in the file stays as it is; a label that occurs more than once gets a running
number after an underscore on every one of its occurrences, in file order (MgO's ``Mg1`` on four atoms:
``Mg1_1`` to ``Mg1_4``), the next free number when a number would give another label of the same file. Positions,
species and the cell are unchanged; Setup's and the deck preview's CIF text (no labels given) is as before."""
from pathlib import Path

import pytest

pytest.importorskip("ase")

REPO = Path(__file__).resolve().parents[1]
MGO_CIF = REPO / "examples" / "gui" / "structures" / "MgO.cif"
NIO_MCIF = REPO / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"


def _loop(text):
    """The atom loop of a CIF: its column names and its rows."""
    lines = [ln.strip() for ln in text.splitlines()]
    i = lines.index("_atom_site_label")
    while lines[i - 1].startswith("_"):
        i -= 1
    head = []
    while lines[i].startswith("_"):
        head.append(lines[i])
        i += 1
    rows = []
    while i < len(lines) and lines[i] and not lines[i].startswith(("loop_", "_", "data_")):
        rows.append(lines[i].split())
        i += 1
    return head, [r for r in rows if len(r) == len(head)]


def _labels(text):
    head, rows = _loop(text)
    col = head.index("_atom_site_label")
    return [r[col] for r in rows]


def _session(path):
    """An editor session of a file, opened as the GUI opens it (its site labels on the atoms)."""
    from mace.gui import editor, structures
    return editor.EditSession(editor.atoms_from_payload(structures.read_structure(path)), path.name)


def _written(sess, site=None):
    """The P1 CIF the GUI writes for the user (the text Export, Save and Save As write)."""
    from mace.gui import saving
    return saving.render(sess, "cif", "p1", **saving.cif_names(sess, site)).decode()


def _like(path, site):
    """A structure with no session (Export of a file in the Files list), with the given site labels."""
    import ase.io
    from mace.gui import server
    return server._SessLike(ase.io.read(str(path)), path.name), site


@pytest.mark.parametrize("path,want", [
    (MGO_CIF, [f"Mg1_{k}" for k in range(1, 5)] + [f"O2_{k}" for k in range(1, 5)]),
    (NIO_MCIF, [f"Ni1_{k}" for k in range(1, 4)] + [f"Ni2_{k}" for k in range(1, 4)]
     + [f"O1_{k}" for k in range(1, 7)]),
])
def test_a_label_on_several_atoms_is_numbered_on_each(path, want):
    sess = _session(path)
    from mace.gui import editor
    shown = editor.site_labels_extra(sess.atoms)["site_labels"]
    text = _written(sess)
    labels = _labels(text)
    assert len(set(labels)) == len(labels), labels
    assert labels == want, labels
    # the screen keeps its labels
    assert editor.site_labels_extra(sess.atoms)["site_labels"] == shown
    assert text.splitlines()[0] == "data_" + path.name.rsplit(".", 1)[0]


def test_labels_that_are_unique_are_written_byte_for_byte_as_before():
    from mace.gui import saving
    site = ["Mg1", "Mg2", "Mg3", "Mg4", "O1", "O2", "O3", "O4x"]
    like, site = _like(MGO_CIF, site)
    assert saving.cif_names(like, site)["labels"] == site
    assert _written(like, site) == like.cif_text("p1", block="MgO", labels=site)
    # a structure with no site labels: the element and the atom's number, as before
    plain, _ = _like(MGO_CIF, None)
    assert saving.cif_names(plain)["labels"] == ["Mg1", "Mg2", "Mg3", "Mg4", "O5", "O6", "O7", "O8"]


def test_a_number_another_label_holds_is_skipped():
    from mace.gui import saving
    site = ["Mg1", "Mg1", "Mg1_2", "Mg1", "O2", "O2", "O2_1", "O2_1"]
    like, site = _like(MGO_CIF, site)
    labels = _labels(_written(like, site))
    assert labels == ["Mg1_1", "Mg1_3", "Mg1_2", "Mg1_4", "O2_2", "O2_3", "O2_1_1", "O2_1_2"], labels
    assert len(set(labels)) == len(labels)
    assert saving.cif_names(like, site)["labels"] == labels
    assert not any(ch.isspace() for lab in labels for ch in lab)


def test_setup_and_the_deck_preview_text_is_as_before():
    sess = _session(MGO_CIF)
    text = sess.cif_text("p1")
    assert text.splitlines()[0] == "data_image0"
    assert _labels(text) == ["Mg1", "Mg2", "Mg3", "Mg4", "O1", "O2", "O3", "O4"]


def _same_atoms(a, b):
    import numpy as np
    assert len(a) == len(b)
    assert a.get_chemical_symbols() == b.get_chemical_symbols()
    assert np.allclose(a.cell.cellpar(), b.cell.cellpar(), atol=1e-6)
    d = a.get_scaled_positions(wrap=True) - b.get_scaled_positions(wrap=True)
    assert np.allclose(d - np.round(d), 0.0, atol=1e-6)


@pytest.mark.parametrize("path", [MGO_CIF, NIO_MCIF])
def test_ase_reads_the_written_file_as_the_structure(path, tmp_path):
    import ase.io
    sess = _session(path)
    out = tmp_path / "written.cif"
    out.write_text(_written(sess))
    _same_atoms(ase.io.read(str(out)), sess.atoms)
    # the other columns of the atom loop are those the per-element labels give (only the labels differ)
    head, rows = _loop(out.read_text())
    col = head.index("_atom_site_label")
    plain = _loop(sess.cif_text("p1"))[1]
    assert [r[:col] + r[col + 1:] for r in rows] == [r[:col] + r[col + 1:] for r in plain]


@pytest.mark.parametrize("path", [MGO_CIF, NIO_MCIF])
def test_pymatgen_reads_the_written_file_as_the_structure(path, tmp_path):
    pytest.importorskip("pymatgen.core")
    import warnings
    import numpy as np
    from pymatgen.io.cif import CifParser
    sess = _session(path)
    out = tmp_path / "written.cif"
    out.write_text(_written(sess))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = CifParser(str(out)).parse_structures(primitive=False)[0]
    a = sess.atoms
    assert len(s) == len(a)
    assert sorted(str(x.specie) for x in s) == sorted(a.get_chemical_symbols())
    want = sorted((sym, *np.round(np.mod(f, 1.0), 6) % 1.0) for sym, f in
                  zip(a.get_chemical_symbols(), a.get_scaled_positions(wrap=True)))
    got = sorted((str(x.specie), *np.round(np.mod(x.frac_coords, 1.0), 6) % 1.0) for x in s)
    assert len(want) == len(got)
    for w, g in zip(want, got):
        assert w[0] == g[0] and np.allclose(w[1:], g[1:], atol=1e-5), (w, g)
