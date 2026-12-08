"""Adapters for tests/data/listed_changes/P4-material-alias.json (B18): the fallback material id.

Both run the real `populate_completed_jobs.distinct_material_id` on a real `MaterialDatabase` in a
temporary folder; only the structure reader (`_structure_key`, which needs ase and real outputs) is
replaced by the structures the case text names, so the adapters run anywhere.

Case text: "<material_id>|<folder>|<formula>|<space group or empty>". The material "<material_id>"
(diamond, C 227) and "<material_id>_<folder>" (hBN, BN 187) are taken, so a calculation of the text's
structure in a folder of that name gets the fallback id.
"""
import hashlib
import re
import tempfile
from pathlib import Path

TAKEN = (("A", ("C", 227)), (None, ("BN", 187)))


def _parse(text):
    material_id, folder, formula, sg = text.split("|")
    return material_id, folder, (formula, int(sg) if sg else None)


class _Structures:
    """_structure_key replaced by a lookup: output path -> (formula, space group)."""

    def __init__(self, mod):
        self.mod, self.keys = mod, {}

    def __enter__(self):
        self.saved = self.mod._structure_key
        self.mod._structure_key = lambda out, inp=None: self.keys.get(str(out))
        return self

    def __exit__(self, *exc):
        self.mod._structure_key = self.saved


def _calc(db, structures, material_id, out, key):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("run\n")
    structures.keys[str(out)] = key
    if not db.get_material(material_id):
        db.create_material(material_id, key[0])
    calc_id = db.create_calculation(material_id, "SP", work_dir=str(out.parent))
    db.update_calculation_status(calc_id, "completed", output_file=str(out))


def _setup(tmp, text, structures):
    from mace.database.materials import MaterialDatabase
    material_id, folder, key = _parse(text)
    db = MaterialDatabase(str(Path(tmp) / "materials.db"), str(Path(tmp) / "structures.db"))
    root = Path(tmp) / "proj"
    for sub, taken in TAKEN:
        mid = material_id if sub else f"{material_id}_{folder}"
        _calc(db, structures, mid, root / (sub or folder) / f"{material_id}_sp.out", taken)
    return db, root, material_id, folder, key


def second_candidate(text):
    """The id a calculation of the text's structure gets in a folder "<folder>" one level down."""
    import mace.database.populate_completed_jobs as pcj
    with tempfile.TemporaryDirectory() as tmp, _Structures(pcj) as structures:
        db, root, material_id, folder, key = _setup(tmp, text, structures)
        out = root / "X" / folder / f"{material_id}_sp.out"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("run\n")
        structures.keys[str(out)] = key
        with db.transaction():
            return pcj.distinct_material_id(db, {"material_id": material_id, "output_file": str(out)}, {})


def alias_lookup(text):
    """An older database holding "<material_id>_<folder>_<path hash>" for the text's structure,
    then a new calculation of it in the same folder: [the id it is filed under, the alias rows
    (alias, material_id)], the path hash written @DIRHASH@."""
    import mace.database.populate_completed_jobs as pcj
    with tempfile.TemporaryDirectory() as tmp, _Structures(pcj) as structures:
        db, root, material_id, folder, key = _setup(tmp, text, structures)
        parent = root / "X" / folder
        h = hashlib.sha1(str(parent.resolve()).encode()).hexdigest()[:6]
        old = f"{material_id}_{folder}_{h}"
        _calc(db, structures, old, parent / f"{material_id}_sp.out", key)
        out = parent / f"{material_id}_sp2.out"
        out.write_text("run\n")
        structures.keys[str(out)] = key
        with db.transaction():
            got = pcj.distinct_material_id(db, {"material_id": material_id, "output_file": str(out)}, {})
        with db._get_connection() as conn:
            rows = []
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                            "AND name = 'material_aliases'").fetchone():
                rows = [list(r) for r in conn.execute(
                    "SELECT alias, material_id FROM material_aliases ORDER BY alias")]

        def norm(s):
            return re.sub(re.escape(old) + r"\b", f"{material_id}_{folder}_@DIRHASH@", s)
        return [norm(got), [[norm(a), norm(m)] for a, m in rows]]
