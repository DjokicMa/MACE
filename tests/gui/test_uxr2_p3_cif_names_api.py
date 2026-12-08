"""U-225, the data block and the labels (G3b-14; round 247 item 8 "a"): a CIF the GUI writes for the user names its
data block after the document (`data_MgO`) and labels its atoms as the Atoms table does, in Export (P1 and
Symmetrized), Save As and the editor's Save as CIF; Setup's and the deck preview's CIF text is as before (no input
deck changes). The real `mace gui`; MgO.cif (site labels Mg1, O2) and the magnetic NiO (Ni1, Ni2, O1)."""
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("ase")
pytest.importorskip("spglib")

DATA = Path(__file__).resolve().parents[1] / "data" / "mcif"
MGO = ["Mg1"] * 4 + ["O2"] * 4
NIO = ["Ni1"] * 3 + ["Ni2"] * 3 + ["O1"] * 6
#: the labels a written P1 CIF carries: a label that repeats gets a running number (S-53, FIX6a row 4)
MGO_P1 = [f"Mg1_{k}" for k in range(1, 5)] + [f"O2_{k}" for k in range(1, 5)]
NIO_P1 = [f"Ni1_{k}" for k in range(1, 4)] + [f"Ni2_{k}" for k in range(1, 4)] + [f"O1_{k}" for k in range(1, 7)]


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3cif")
    root = tmp / "demo"
    (root / "structures").mkdir(parents=True)
    shutil.copy(H.EXAMPLES / "structures" / "MgO.cif", root / "structures" / "MgO.cif")
    shutil.copy(DATA / "NiO_afm_R-3m.mcif", root / "structures" / "NiO_afm_R-3m.mcif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    yield base, root
    proc.terminate()
    proc.wait(timeout=15)


def _labels(text):
    """The _atom_site_label column of a CIF's atom loop."""
    head, rows = _loop(text)
    col = head.index("_atom_site_label")
    return [r[col] for r in rows]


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


def _export(base, rel, mode="p1"):
    st, _, body = U.req(base, "api/structure/export", {"format": "cif", "cif_mode": mode, "source": {"path": rel}})
    assert st == 200, body
    return body if isinstance(body, str) else body.decode()


@pytest.mark.parametrize("rel,block,labels", [("structures/MgO.cif", "data_MgO", MGO_P1),
                                              ("structures/NiO_afm_R-3m.mcif", "data_NiO_afm_R-3m", NIO_P1)])
def test_export_names_the_block_and_the_labels(served, rel, block, labels):
    base, _ = served
    text = _export(base, rel)
    assert text.splitlines()[0] == block, text[:80]
    assert _labels(text) == labels
    if rel.endswith("MgO.cif"):
        assert _export(base, rel, "symmetrized").splitlines()[0] == block


def test_save_as_and_save_as_cif_name_the_block_and_the_labels(served):
    base, root = served
    st, _, s = U.req(base, "api/structure?path=structures/MgO.cif")
    st, _, o = U.post(base, "api/edit/open", {"path": "structures/MgO.cif", "expected": s["file"]})
    assert st == 200, o
    st, _, r = U.post(base, "api/structure/save", {"session": o["session"], "base_rev": o["rev"],
                                                   "path": "MgO_saved_as.cif", "format": "cif", "cif_mode": "p1"})
    assert st == 200, r
    text = (root / "MgO_saved_as.cif").read_text()
    assert text.splitlines()[0] == "data_MgO" and _labels(text) == MGO_P1
    st, _, r = U.post(base, "api/edit/save_cif", {"session": o["session"], "name": "MgO_save_cif.cif", "mode": "p1"})
    assert st == 200, r
    text = (root / "MgO_save_cif.cif").read_text()
    assert text.splitlines()[0] == "data_MgO" and _labels(text) == MGO_P1


def test_setup_and_the_deck_preview_get_the_text_as_before():
    from ase.io import read
    from mace.gui import editor
    atoms = read(str(H.EXAMPLES / "structures" / "MgO.cif"))
    s = editor.EditSession(atoms, "MgO.cif")
    text = s.cif_text("p1")
    assert text.splitlines()[0] == "data_image0" and _labels(text) == ["Mg1", "Mg2", "Mg3", "Mg4", "O1", "O2", "O3", "O4"]
    named = s.cif_text("p1", block="MgO", labels=MGO)
    assert named.splitlines()[0] == "data_MgO" and _labels(named) == MGO
    # the cell and the atoms are the same: only the block and the label column differ
    head, rows = _loop(text)
    col = head.index("_atom_site_label")
    assert [r[:col] + r[col + 1:] for r in _loop(named)[1]] == [r[:col] + r[col + 1:] for r in rows]
    cell = [ln for ln in text.splitlines() if ln.startswith("_cell_")]
    assert cell and cell == [ln for ln in named.splitlines() if ln.startswith("_cell_")]


def test_one_safe_name_rule():
    from mace.gui import saving
    assert saving.safe_name("MgO (dropped 2)") == "MgO_dropped_2_"
    assert saving.safe_name("") == "structure"
    assert saving.safe_name("x" * 80) == "x" * 60
