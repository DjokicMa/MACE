"""The isosurface browser draws each cube's own atoms (mace/plotting/engines/crystal_cubeviz_plotly.py).

It kept the atoms by ``id(cube)``. Python gives a freed object's id to a new one, so a later cube of the same run was
drawn with an earlier one's atoms."""
import numpy as np
import pytest

pytest.importorskip("plotly")
E = pytest.importorskip("mace.plotting.engines.crystal_cubeviz_plotly")


def _write(path, x):
    """A small density cube with one carbon atom at ``x`` bohr along a."""
    n = 8
    rho = np.exp(-((np.indices((n, n, n)) - (n - 1) / 2) ** 2).sum(0) / 4)
    lines = ["cube", "test", "    1 0.0 0.0 0.0"]
    lines += [f"{n:5d} " + " ".join("0.500000" if i == j else "0.000000" for j in range(3)) for i in range(3)]
    lines.append(f"    6 6.000000 {x:.6f} 1.750000 1.750000")
    for row in rho.reshape(-1, n):
        v = [f"{r:13.5E}" for r in row]
        lines += ["".join(v[:6]), "".join(v[6:])]
    path.write_text("\n".join(lines) + "\n")
    return path


def _drawn(fig):
    """The atoms' x in bohr, one set per step of the slider."""
    return [{round(float(t.x[0]) / E.BOHR_TO_ANGSTROM, 4) for t in f.data if t.type == "scatter3d" and t.mode == "markers"}
            for f in fig.frames]


def _browse(path):
    return _drawn(E.plot_isosurface_browser_optimized(E.CubeFile(str(path)), n_values=2, quality="fast"))


def test_cubes_drawn_one_after_the_other_have_their_own_atoms(tmp_path):
    xs = [round(0.25 * (k + 1), 2) for k in range(10)]
    for k, x in enumerate(xs):
        steps = _browse(_write(tmp_path / f"c{k}_DENS.CUBE", x))
        assert steps and all(s == {x} for s in steps), (k, x, steps)


def test_a_cube_whose_atoms_changed_is_drawn_with_the_new_ones(tmp_path):
    cube = E.CubeFile(str(_write(tmp_path / "c_DENS.CUBE", 1.0)))
    assert {1.0} in _drawn(E.plot_isosurface_browser_optimized(cube, n_values=2, quality="fast"))
    cube.atomic_positions = [np.array([2.0, 1.75, 1.75])]
    assert all(s == {2.0} for s in _drawn(E.plot_isosurface_browser_optimized(cube, n_values=2, quality="fast")))


def test_no_atoms_when_they_are_off(tmp_path):
    cube = E.CubeFile(str(_write(tmp_path / "c_DENS.CUBE", 1.0)))
    assert not any(_drawn(E.plot_isosurface_browser_optimized(cube, n_values=2, quality="fast", show_atoms=False)))
