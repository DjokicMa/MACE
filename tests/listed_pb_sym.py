"""Adapters for tests/data/listed_changes/PB-SYM-setting.json, PB-SYM-larger-cell.json, PB-SYM-group1.json and
PB-SYM-lowdim.json.

`deck_geometry(text)`: the geometry block ``mace convert`` writes for the CIF ``text`` as a 3D deck with the
hand-off's SP options (HSE06-D3, POB-TZVP-REV2): ``[flags, space group number, cell numbers, records]``, each
record ``[Z, x, y, z]`` as the deck has it (6 decimals).

`low_deck(text, dimensionality, group=None)`: what ``mace convert`` writes for the CIF ``text`` as a SLAB,
POLYMER or MOLECULE deck with the same options and ``layer_group`` / ``rod_group`` set to ``group``: ``[keyword,
group, records]``, or ``["refused", the first words of the reason]`` when no deck is written.

`cell_atoms(text)`: how many atoms the shared CIF reader (``mace.utils.cif_symbols.read_cif``: the GUI, every
``mace convert --code`` and ``mace preopt``) builds from the CIF ``text``.
"""
import contextlib
import io
import tempfile
from pathlib import Path


def deck_geometry(text):
    import pytest
    pytest.importorskip("ase")      # NewCifToD12 reads the CIF with ase
    pytest.importorskip("spglib")   # the setting of the cell is read with spglib
    from listed_fix_p3b import _options
    from mace.codes.crystal.d12 import NewCifToD12
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "s.cif").write_text(text, encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            NewCifToD12.process_cifs(str(folder), _options("CRYSTAL"), str(folder), interactive=False)
        (deck,) = folder.glob("*.d12")
        lines = deck.read_text(encoding="utf-8").splitlines()
    n = int(lines[5])
    records = [[int(p[0]), round(float(p[1]), 6), round(float(p[2]), 6), round(float(p[3]), 6)]
               for p in (line.split() for line in lines[6:6 + n])]
    return [lines[2].strip(), int(lines[3]), [round(float(v), 6) for v in lines[4].split()], records]


def cell_atoms(text):
    import warnings
    import pytest
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from mace.utils import cif_symbols
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "s.cif"
        path.write_text(text, encoding="utf-8")
        with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            return len(cif_symbols.read_cif(path))


def low_deck(text, dimensionality, group=None):
    import pytest
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from listed_fix_p3b import _options
    from mace.codes.crystal.d12 import NewCifToD12
    options = dict(_options(dimensionality))
    if group is not None:
        options[{"SLAB": "layer_group", "POLYMER": "rod_group"}[dimensionality]] = group
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "s.cif").write_text(text, encoding="utf-8")
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            try:
                NewCifToD12.process_cifs(str(folder), options, str(folder), interactive=False)
            except NewCifToD12.SpinRefused:
                pass
        decks = sorted(folder.glob("*.d12"))
        if not decks:
            reason = [ln.split("Aborting D12 file creation: ", 1)[1] for ln in " ".join(said.getvalue().split()).split("[ERROR] ")
                      if "Aborting D12 file creation: " in ln]
            return ["refused", " ".join((reason[0] if reason else "").split()[:8])]
        lines = decks[0].read_text(encoding="utf-8").splitlines()
    i = lines.index(dimensionality) + (2 if dimensionality == "MOLECULE" else 3)
    n = int(lines[i].split()[0])
    return [dimensionality, int(lines[lines.index(dimensionality) + 1]),
            [[int(w[0]), round(float(w[1]), 6), round(float(w[2]), 6), round(float(w[3]), 6)]
             for w in (line.split() for line in lines[i + 1:i + 1 + n])]]
