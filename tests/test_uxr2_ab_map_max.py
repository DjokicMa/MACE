"""A potential map whose maximum lies on a nucleus says so in a note (U-389, EXT2-06; R456-B-2 kept).

The suite's hBN CHARGE+POTENTIAL stores "Potential map max 84,826,870,686 V": the POTM grid point on B1 (3.1e9 a.u.),
no property of the material. The stored extremes stay the grid's (R456-B-2: the complete record; no second value
"away from the nuclei" is stored without a cited convention). When the maximum lies within 0.1 Å of an atom (its
periodic images included), map_potential_max_note says so, with the atom and the distance; a maximum away from every
atom, or a map whose atoms are not read, has no note. The grid is the GUI's map reader's
(mace.gui.maps.map_payload); the nearest atom is computed here, by brute force.
"""
import itertools
import lzma
import shutil
import sqlite3

import pytest

from test_value_parity_routes import REPO_ROOT, cli

HARTREE_EV = 27.211386245988
SUITE = REPO_ROOT / "examples" / "suite"
RUNS = {"hBN_potential.out": "3-slab-2d/hBN/CHARGE+POTENTIAL", "diamond_potential.out": "2-dense-3d/diamond/CHARGE+POTENTIAL",
        "EC_potential.out": "5-molecule-0d/EC/CHARGE+POTENTIAL"}


def _copy(rel, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted((SUITE / rel).iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            shutil.copyfile(p, dst / p.name)
    return dst


def _grid_max(f25, out):
    """(grid maximum in V, nearest atom's distance in Å) of the first POTM map."""
    from mace.gui import maps
    from mace.properties.defs import charge_potential as C
    m = next(m for m in maps.map_payload(f25)["maps"] if m["label"] == "Electrostatic potential")
    v, i, j = max((v, i, j) for j, col in enumerate(m["values"]) for i, v in enumerate(col))
    cell, atoms, dim = C._atoms_of(out)
    images = [[a["cart"][k] + sum(s[r] * cell[r][k] for r in range(3)) for k in range(3)]
              for a in atoms for s in itertools.product(*[(-1, 0, 1) if k < dim else (0,) for k in range(3)])]
    p = C._map_point(m, i, j)
    return v * HARTREE_EV, min(sum((p[k] - q[k]) ** 2 for k in range(3)) ** 0.5 for q in images)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("maps")
    for name, rel in RUNS.items():
        _copy(rel, tmp / "s" / rel)
    cli(tmp, "analyze", "--extract-properties", tmp / "s", "--db-path", tmp / "m.db")
    with sqlite3.connect(str(tmp / "m.db")) as conn:
        rows = conn.execute("SELECT c.output_file, p.property_name, p.property_value, p.property_value_text "
                            "FROM properties p JOIN calculations c ON c.calc_id = p.calc_id "
                            "WHERE p.property_name LIKE 'map_potential_max%'").fetchall()
    got = {}
    for f, n, v, t in rows:
        got.setdefault(f.replace("\\", "/").rsplit("/", 1)[-1], {})[n] = v if v is not None else t
    return tmp, got


@pytest.mark.parametrize("name, vmax, note", [
    ("hBN_potential.out", 84826870686, "the grid's maximum lies on a nucleus (B1, 0.000 Å away)"),
    ("diamond_potential.out", 1778.3756578589243, "the grid's maximum lies on a nucleus (C2, 0.040 Å away)")])
def test_a_maximum_on_a_nucleus_keeps_its_value_and_says_so(stored, name, vmax, note):
    tmp, got = stored
    d = tmp / "s" / RUNS[name]
    top, dist = _grid_max(d / name.replace(".out", ".f25"), d / name)
    assert top == pytest.approx(vmax, rel=1e-9) and dist <= 0.1
    assert got[name]["map_potential_max"] == pytest.approx(vmax, rel=1e-9)
    assert got[name]["map_potential_max_note"] == note


def test_no_note_without_the_atoms(stored):
    _, got = stored
    assert "map_potential_max" in got["EC_potential.out"] and "map_potential_max_note" not in got["EC_potential.out"]


def test_no_note_for_a_maximum_away_from_every_atom():
    from mace.properties.defs import charge_potential as C
    assert C.on_nucleus_note({"max_nearest": {"atom": "C1", "distance_A": 0.5}}) is None
    assert C.on_nucleus_note({"max_nearest": {"atom": "C1", "distance_A": 0.1}}) == \
        "the grid's maximum lies on a nucleus (C1, 0.100 Å away)"
    assert C.on_nucleus_note({}) is None


def test_the_note_key_is_registered():
    from mace.properties import display, registry
    out = {o.name: o for o in registry.get("map_extrema").outputs}
    assert (out["map_potential_max_note"].unit, out["map_potential_max_note"].type) == ("category", "text")
    assert display.describe("map_potential_max_note")["label"] == "Note on the potential map max"
