"""A cube drawn from materials.db (its file gone) into a folder -o names is recorded in that folder's
.mace_names.json as a cube drawn from its file is (S-64), so that a later cube of the same name is named apart and
neither figure replaces the other. Both orders: the stored cube first, then a file of its name; a file first, then
the stored cube. The run is the example suite's hBN CHARGE+POTENTIAL run, as in test_db_arrays_traj_cube.py."""
import hashlib
import json
import lzma
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_db_arrays_traj_cube as M  # noqa: E402

NAME = "hBN_charge+potential_POT.CUBE"
FIG = "hBN_charge+potential_POT.slice.html"


def _run(folder: Path) -> Path:
    """The suite's hBN CHARGE+POTENTIAL run in ``folder`` (its .xz cubes decompressed), registered with its output
    in ``folder/materials.db`` and its cubes stored."""
    from mace.database import arrays
    folder.mkdir(parents=True)
    for f in M.SUITE_RUN.iterdir():
        if not f.name.startswith("hBN_charge+potential"):
            continue
        if f.name.endswith(".xz"):
            with lzma.open(f) as zin, open(folder / f.name[:-3], "wb") as out:
                shutil.copyfileobj(zin, out)
        else:
            shutil.copyfile(f, folder / f.name)
    out = folder / "hBN_charge+potential.out"
    db = M._db(folder)
    db.create_material("hBN", "BN", dimensionality="SLAB")
    cid = db.create_calculation("hBN", "CHARGE+POTENTIAL", work_dir=str(folder))
    db.update_calculation_status(cid, "completed", output_file=str(out))
    with db._get_connection() as conn:
        assert arrays.write_run(conn, "hBN", cid, out, ("cube",)) == {"cube": 2}
    return folder


@pytest.fixture()
def cubes(tmp_path):
    """``a``: the run with its POT cube gone (stored only); ``b``: another cube of the same name, a file (the POT
    cube with its title line changed)."""
    pytest.importorskip("plotly")
    a = _run(tmp_path / "a")
    b = tmp_path / "b"
    b.mkdir()
    _, rest = (a / NAME).read_bytes().split(b"\n", 1)
    (b / NAME).write_bytes(b"another title\n" + rest)
    (a / NAME).unlink()
    return a, b


def _draw(cube: Path, out: Path, tmp: Path, db: Path = None):
    args = ["plotting", "--cube", cube, *(["--db", db] if db else []), "--view", "slice", "--format", "html",
            "-o", out]
    said = M._cli(args, tmp, M._env(tmp))
    assert said.returncode == 0, said.stdout[-2000:] + said.stderr[-2000:]
    return said.stdout


def _recorded(out: Path) -> dict:
    record = out / ".mace_names.json"
    return json.loads(record.read_text(encoding="utf-8"))["names"] if record.exists() else {}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _figures(out: Path):
    return sorted(p.name for p in out.iterdir() if p.name.endswith(".html"))


def _entry(rec: dict, figure: str, source: str):
    entry = rec.get(figure)
    assert entry is not None, (figure, "not recorded", rec)
    assert entry["source"] == source, entry
    assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), entry
    return entry


def test_a_stored_cube_then_a_file_of_its_name_keeps_and_records_both(cubes, tmp_path):
    a, b = cubes
    out = tmp_path / "X"
    assert "not here, drawn from the database" in _draw(a / NAME, out, tmp_path, a / "materials.db")
    stored = _sha(out / FIG)
    _entry(_recorded(out), FIG, "../a/" + NAME)
    _draw(b / NAME, out, tmp_path)
    assert _figures(out) == [FIG, "hBN_charge+potential_POT_b.slice.html"], _figures(out)
    assert _sha(out / FIG) == stored                    # the stored cube's figure is not written over
    rec = _recorded(out)
    one = _entry(rec, FIG, "../a/" + NAME)
    two = _entry(rec, "hBN_charge+potential_POT_b.slice.html", "../b/" + NAME)
    assert one["sha256"] != two["sha256"], rec
    # the same stored cube again: its own figure, drawn in place
    _draw(a / NAME, out, tmp_path, a / "materials.db")
    assert _figures(out) == [FIG, "hBN_charge+potential_POT_b.slice.html"], _figures(out)
    assert _recorded(out) == rec


def test_a_file_then_the_stored_cube_of_its_name_records_both(cubes, tmp_path):
    a, b = cubes
    out = tmp_path / "Y"
    _draw(b / NAME, out, tmp_path)
    drawn = _sha(out / FIG)
    _draw(a / NAME, out, tmp_path, a / "materials.db")
    assert _figures(out) == [FIG, "hBN_charge+potential_POT_a.slice.html"], _figures(out)
    assert _sha(out / FIG) == drawn
    rec = _recorded(out)
    _entry(rec, FIG, "../b/" + NAME)
    _entry(rec, "hBN_charge+potential_POT_a.slice.html", "../a/" + NAME)
    assert not list(tmp_path.glob("mace-stored-cube-*"))          # the temporary copy is gone
