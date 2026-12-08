"""PF-2b: CubeFile.read_cube parses faster and gives the same values, bit for bit.

mace plotting's CubeFile reader (mace/plotting/engines/crystal_cubeviz_plotly.py) feeds the GUI's
volume view, `mace plotting` cubes and the volumetric properties stored in materials.db (Bader
charges, the cell dipole, porosity, a cube's dimensionality). Its data loop was rewritten for speed
only, so a change in the last bit would be invisible and permanent.

The reader as it was before PF-2b is kept below as a private reference copy, verbatim (never loaded
from git history: CI's clone is shallow). The product must give what the copy gives: every attribute
the same (arrays of the same dtype, shape and bytes, and the same strides, contiguity and ownership;
np.array_equal would take -0.0 for 0.0 and fail on nan), floats with the same float.hex, the same
printed lines, or the same exception type and message. Synthetic cubes cover the edge cases (too few
or too many values, bad tokens, line endings, special values), each also with chunks of 64 bytes and
of 1 byte; the repo's example suite and, when it is bound, the test/ corpus cover real output. The
corpus part also shows that mace.orbitals.cube.read_cube, the other cube parser, gives the same bytes
wherever both apply (DUPLICATES D12). Peak memory is measured in fresh processes; timings are
printed, never asserted.
"""
import contextlib
import dataclasses
import inspect
import io
import lzma
import os
import random
import statistics
import struct
import subprocess
import sys
import textwrap
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT
from helpers import CORPUS, minimal_env
from mace.plotting.engines import crystal_cubeviz_plotly as E

SUITE = REPO_ROOT / "examples" / "suite"
BIG = "4LG_FSI_TopMiddleBottom_2x2_ABAB_charge+potential_DENS.CUBE"     # the corpus's largest cube (104 MB)
CHUNKS = (None, 64, 1)          # the product's chunk size, and chunk edges inside every line


# ---------------------------------------------------------------- reference copy (before PF-2b)
def _legacy_read_cube(self):
    """Read cube file and extract all information."""
    with open(self.filename, 'r') as f:
        # Read header
        self.comment1 = f.readline().strip()
        self.comment2 = f.readline().strip()

        # Extract cell parameters from comment if available
        self._parse_cell_parameters()

        # Read atoms and origin
        line = f.readline().split()
        self.natoms = int(line[0])
        self.origin = np.array([float(line[1]), float(line[2]), float(line[3])])

        # Read voxel information
        for i in range(3):
            line = f.readline().split()
            self.nvoxels[i] = int(line[0])
            self.voxel_vectors[i] = np.array([float(line[1]), float(line[2]), float(line[3])])

        # Calculate full lattice vectors
        self.lattice_vectors = np.zeros((3, 3))
        for i in range(3):
            self.lattice_vectors[i] = self.voxel_vectors[i] * self.nvoxels[i]

        # Check if non-orthogonal
        if (abs(self.voxel_vectors[1, 0]) > 1e-6 or
            abs(self.voxel_vectors[2, 0]) > 1e-6 or
            abs(self.voxel_vectors[2, 1]) > 1e-6):
            print(f"\nNote: Non-orthogonal lattice detected")
            print(f"Lattice vectors (Bohr):")
            for i in range(3):
                print(f"  {'abc'[i]}: [{self.lattice_vectors[i, 0]:.3f}, "
                      f"{self.lattice_vectors[i, 1]:.3f}, {self.lattice_vectors[i, 2]:.3f}]")

        # Read atomic positions
        for i in range(abs(self.natoms)):
            line = f.readline().split()
            atomic_number = int(line[0])
            charge = float(line[1])
            position = np.array([float(line[2]), float(line[3]), float(line[4])])
            self.atomic_numbers.append(atomic_number)
            self.atomic_positions.append(position)

        # Multi-dataset cubes (Gaussian convention): a NEGATIVE atom count
        # means an extra "m id1..idm" line follows the atom block, and the
        # volumetric data interleaves m values per grid point. CRYSTAL emits
        # positive natoms (m=1) -- this is foreign-cube interop hardening.
        self.n_datasets = 1
        self.dataset_ids = []
        self.data_all = None
        if self.natoms < 0:
            dset_line = f.readline().split()
            if dset_line:
                self.n_datasets = int(dset_line[0])
                self.dataset_ids = [int(x) for x in dset_line[1:1 + self.n_datasets]]

        # Read volumetric data
        data_list = []
        for line in f:
            data_list.extend([float(x) for x in line.split()])

        nx, ny, nz = (int(self.nvoxels[0]), int(self.nvoxels[1]), int(self.nvoxels[2]))
        expected = nx * ny * nz * self.n_datasets
        if len(data_list) != expected:
            print(f"  Warning: cube data length {len(data_list)} != expected {expected} "
                  f"(nx*ny*nz*n_datasets); using the first {expected} values.")

        arr = np.array(data_list[:expected])
        if self.n_datasets > 1:
            # dataset index is fastest-varying within each grid point
            self.data_all = arr.reshape(nx, ny, nz, self.n_datasets)
            self.data = self.data_all[..., 0]
        else:
            self.data = arr.reshape(nx, ny, nz)


def _bare(path, z_shift=0.0, wrap_atoms=True, skip_vacuum_detection=False):
    """A CubeFile as __init__ has built it when it calls read_cube."""
    c = E.CubeFile.__new__(E.CubeFile)
    c.filename = str(path)
    c.comment1 = ""
    c.comment2 = ""
    c.natoms = 0
    c.origin = np.zeros(3)
    c.nvoxels = np.zeros(3, dtype=int)
    c.voxel_vectors = np.zeros((3, 3))
    c.lattice_vectors = None
    c.atoms = []
    c.atomic_numbers = []
    c.atomic_positions = []
    c.data = None
    c.data_type = None
    c.is_2d = False
    c.z_vacuum = 0.0
    c.cell_parameters = {}
    c.crystal_system = 'unknown'
    c.z_shift = z_shift
    c.wrap_atoms = wrap_atoms
    c.cell_dims = None
    c.skip_vacuum_detection = skip_vacuum_detection
    c.orbital = None
    c.is_molecule = False
    return c


# ---------------------------------------------------------------- comparison
def _hex(x):
    try:
        return float(x).hex()
    except (TypeError, ValueError):
        return repr(x)


def _same(a, b, where="result", layout=True):
    """a and b are the same value: the same types, ndarray dtype, shape and bytes (and with
    ``layout`` the same strides, contiguity, ownership and base shape), float.hex, recursively
    through lists, tuples and dicts (keys in the same order)."""
    assert type(a) is type(b), f"{where}: {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype, f"{where}: dtype {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{where}: shape {a.shape} != {b.shape}"
        if a.tobytes() != b.tobytes():
            fa, fb = a.reshape(-1), b.reshape(-1)
            i = next(i for i in range(fa.size) if fa[i:i + 1].tobytes() != fb[i:i + 1].tobytes())
            idx = [int(n) for n in np.unravel_index(i, a.shape)]
            raise AssertionError(f"{where}{idx}: legacy {_hex(fa[i])}, new {_hex(fb[i])}")
        if layout:
            assert a.strides == b.strides, f"{where}: strides {a.strides} != {b.strides}"
            for flag in ("c_contiguous", "f_contiguous", "owndata", "writeable"):
                assert getattr(a.flags, flag) == getattr(b.flags, flag), f"{where}: {flag} differs"
            assert (a.base is None) == (b.base is None), f"{where}: base {type(a.base)} != {type(b.base)}"
            if a.base is not None:
                sa, sb = getattr(a.base, "shape", None), getattr(b.base, "shape", None)
                assert sa == sb, f"{where}: base shape {sa} != {sb}"
    elif isinstance(a, float):
        assert a.hex() == b.hex(), f"{where}: legacy {a.hex()}, new {b.hex()}"
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{where}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]", layout)
    elif isinstance(a, dict):
        assert list(a) == list(b), f"{where}: keys {list(a)} != {list(b)}"
        for k in a:
            _same(a[k], b[k], f"{where}[{k!r}]", layout)
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def _run(fn, *args):
    """("ok", result, stdout, warnings) or ("raise", type, message, stdout, warnings)."""
    out = io.StringIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with contextlib.redirect_stdout(out):
                res = fn(*args)
        except Exception as e:
            outcome = ("raise", type(e), str(e))
        else:
            outcome = ("ok", res)
    return outcome + (out.getvalue(), [(w.category, str(w.message)) for w in caught])


def _agree(old, new, where):
    """The legacy and the new outcome are the same (result or exception, output, warnings)."""
    assert old[0] == new[0], (f"{where}: legacy {old[0]} {old[1:3] if old[0] == 'raise' else ''}, "
                              f"new {new[0]} {new[1:3] if new[0] == 'raise' else ''}")
    if old[0] == "raise":
        assert (old[1], old[2]) == (new[1], new[2]), \
            f"{where}: legacy {old[1].__name__}: {old[2]}, new {new[1].__name__}: {new[2]}"
    else:
        _same(old[1], new[1], where)
    assert old[-2] == new[-2], f"{where}: printed {old[-2]!r}, new {new[-2]!r}"
    assert old[-1] == new[-1], f"{where}: warnings {old[-1]}, new {new[-1]}"


def _read_only(path, fn):
    """(outcome, every attribute) of ``fn`` (a read_cube) on a bare instance."""
    c = _bare(path)
    outcome = _run(fn, c)
    return outcome, dict(vars(c))


def _check_read(path):
    """read_cube alone, legacy vs product: the same outcome and every attribute the same.
    Returns (legacy attributes, product attributes, product outcome)."""
    old, old_vars = _read_only(path, _legacy_read_cube)
    new, new_vars = _read_only(path, E.CubeFile.read_cube)
    _agree(old, new, f"{Path(path).name} read_cube")
    _same(old_vars, new_vars, f"{Path(path).name} attributes")
    return old_vars, new_vars, new


@contextlib.contextmanager
def _legacy_reader():
    """CubeFile.read_cube replaced by the reference copy (for the paths that build a CubeFile)."""
    saved = E.CubeFile.__dict__["read_cube"]
    E.CubeFile.read_cube = _legacy_read_cube
    try:
        yield
    finally:
        E.CubeFile.read_cube = saved


def _check_whole(path):
    """CubeFile(path) and CubeFile(path, skip_vacuum_detection=True): every attribute and the
    printed lines the same with the legacy and the product reader."""
    for skip in (False, True):
        def build():
            return dict(vars(E.CubeFile(str(path), skip_vacuum_detection=skip)))
        with _legacy_reader():
            old = _run(build)
        new = _run(build)
        _agree(old, new, f"{Path(path).name} CubeFile(skip_vacuum_detection={skip})")


def _check_gui_db(path):
    """The GUI's volume document (gui.volume.load_job) and the DB's volumetric grid
    (properties.volumetric.load) the same with the legacy and the product reader."""
    from mace.gui import volume
    from mace.properties import volumetric

    def grid():
        volumetric._CACHE.clear()
        try:
            g = volumetric.load(str(path))
            return {f.name: getattr(g, f.name) for f in dataclasses.fields(g)}
        finally:
            volumetric._CACHE.clear()

    for name, fn in (("load_job", lambda: volume.load_job(path=str(path))), ("volumetric.load", grid)):
        with _legacy_reader():
            old = _run(fn)
        new = _run(fn)
        _agree(old, new, f"{Path(path).name} {name}")


# ---------------------------------------------------------------- D12: the two cube parsers
class _D12:
    """mace.orbitals.cube.read_cube's array vs CubeFile's, on every cube both read the same way."""

    def __init__(self):
        self.agree = 0
        self.skipped = []

    def add(self, path, old_vars, new_vars, new):
        from mace.orbitals import cube as ocube
        name = Path(path).name
        if new[0] == "raise":
            self.skipped.append((name, f"CubeFile raises {new[1].__name__}"))
        elif new_vars["n_datasets"] != 1:
            self.skipped.append((name, f"{new_vars['n_datasets']} datasets (orbitals reads one)"))
        elif "Warning: cube data length" in new[-2]:
            self.skipped.append((name, "value count != nx*ny*nz (orbitals truncates without a warning)"))
        else:
            data = ocube.read_cube(str(path))[1]
            _same(old_vars["data"], data, f"{name} orbitals.cube vs legacy", layout=False)
            _same(new_vars["data"], data, f"{name} orbitals.cube vs CubeFile", layout=False)
            self.agree += 1

    def report(self, label):
        lines = [f"PF-2b D12 ({label}): {self.agree} cubes byte-identical in orbitals.cube.read_cube, "
                 f"the legacy and the new CubeFile.read_cube; not compared: {len(self.skipped)}"]
        lines += [f"  {n}: {why}" for n, why in self.skipped]
        return "\n".join(lines)


# ---------------------------------------------------------------- synthetic cubes
def _vals(n, seed=7):
    rng = random.Random(seed)
    return [f"{rng.gauss(0, 1) * 10 ** rng.randint(-8, 3):13.5E}" for _ in range(n)]


def _write_cube(path, values, natoms=2, nvox=(2, 3, 4), datasets=None, voxel=None, comment2="synthetic cube",
                eol="\n", sep="  ", per_line=6, last_eol=True, blank_every=0):
    voxel = voxel or [[0.2, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.4]]
    lines = ["CRYSTAL CUBE (PF-2b)", comment2, f"{natoms:5d}    0.000000    0.000000    0.000000"]
    for n, v in zip(nvox, voxel):
        lines.append(f"{n:5d} {v[0]:11.6f} {v[1]:11.6f} {v[2]:11.6f}")
    for i in range(abs(natoms)):
        lines.append(f"{6:5d} {6.0:11.6f} {0.1 * i:11.6f} {0.0:11.6f} {0.0:11.6f}")
    if datasets is not None:
        lines.append(datasets)
    for k, i in enumerate(range(0, len(values), per_line)):
        lines.append(sep.join(values[i:i + per_line]))
        if blank_every and k % blank_every == 0:
            lines.append("")
    path.write_bytes((eol.join(lines) + (eol if last_eol else "")).encode("ascii"))
    return path


def _with(values, at):
    """``values`` with the tokens of ``at`` ({index: token}) put in."""
    out = list(values)
    for i, tok in at.items():
        out[i] = tok
    return out


_SPECIAL = ["-0.00000E+00", "0.00000E+00", "4.94066E-324", "2.22507E-308", "1.00000E+308", "1E+308", "1E-320",
            "inf", "nan", "-inf", "-nan", "NaN", "Infinity", "+0.0", "1E+400", "-1E-400"]

CASES = {
    "positive": dict(values=_vals(24)),
    "negative_natoms_two_datasets": dict(values=_vals(48), natoms=-2, datasets="    2   10   11"),
    "negative_natoms_one_dataset": dict(values=_vals(24), natoms=-1, datasets="    1    7"),
    "negative_natoms_no_dataset_line": dict(values=_vals(24), natoms=-1),
    "special_values": dict(values=_SPECIAL + _vals(8)),
    "too_few": dict(values=_vals(23)),
    "too_many": dict(values=_vals(30)),
    "too_few_two_datasets": dict(values=_vals(47), natoms=-2, datasets="    2   10   11"),
    "too_many_two_datasets": dict(values=_vals(55), natoms=-2, datasets="    2   10   11"),
    "zero_voxels": dict(values=[], nvox=(0, 3, 4)),
    "zero_voxels_with_values": dict(values=_vals(6), nvox=(0, 3, 4)),
    "negative_voxel_count": dict(values=_vals(24), nvox=(-2, 3, 4)),
    "no_data": dict(values=[]),
    "bad_token_first_line": dict(values=_with(_vals(24), {0: "x"})),
    "bad_token_middle": dict(values=_with(_vals(24), {12: "1.0.0"})),
    "bad_token_last_line": dict(values=_with(_vals(24), {23: "abc"})),
    "bad_token_after_expected": dict(values=_with(_vals(28), {26: "x"})),
    "crystal_overflow_token": dict(values=_with(_vals(24), {7: "-3.272223981519-101"})),
    "crystal_stars": dict(values=_with(_vals(24), {15: "*******"})),
    "two_bad_tokens": dict(values=_with(_vals(24), {5: "first", 17: "second"})),
    "crlf": dict(values=_vals(24), eol="\r\n"),
    "cr_only": dict(values=_vals(24), eol="\r"),
    "crlf_bad_token": dict(values=_with(_vals(24), {9: "1.0d0"}), eol="\r\n"),
    "no_last_newline": dict(values=_vals(24), last_eol=False),
    "tabs_and_spaces": dict(values=_vals(24), sep=" \t  \t"),
    "odd_ascii_whitespace": dict(values=_vals(24), sep="\x0b \x0c\x1c\x1f"),
    "blank_lines": dict(values=_vals(24), blank_every=1),
    "one_long_line": dict(values=_vals(210), nvox=(5, 6, 7), per_line=10 ** 6),
    "one_value_per_line": dict(values=_vals(24), per_line=1),
    "non_orthogonal": dict(values=_vals(24), voxel=[[0.2, 0.0, 0.0], [-0.1, 0.17, 0.0], [0.05, 0.05, 0.4]],
                           comment2="  2.46 2.46 20.0 90.0 90.0 120.0"),
    "cell_parameters_comment": dict(values=_vals(24), comment2="CELL 5.0 5.0 5.0 90.0 90.0 90.0 cubic"),
    "random_formats": dict(values=[f"{float(t):.17g}" if i % 3 else repr(float(t)) for i, t in
                                   enumerate(_vals(210, seed=11))], nvox=(5, 6, 7)),
}


@pytest.mark.parametrize("chunk", CHUNKS, ids=lambda c: f"chunk{c or 'default'}")
@pytest.mark.parametrize("name", sorted(CASES))
def test_synthetic_cubes_agree(isolated_dir, monkeypatch, name, chunk):
    path = _write_cube(isolated_dir / f"{name}.cube", **CASES[name])
    if chunk is not None:
        monkeypatch.setattr(E, "_CUBE_CHUNK_BYTES", chunk)
    _, new_vars, new = _check_read(path)
    if new[0] == "ok":
        _check_whole(path)
    if name == "too_many":
        assert "Warning: cube data length 30 != expected 24" in new[-2]
        assert new_vars["data"].base.flags.owndata and new_vars["data"].base.shape == (24,)
    if name.startswith("bad_token") or name in ("crystal_overflow_token", "crystal_stars", "crlf_bad_token"):
        assert new[1] is ValueError and new[2].startswith("could not convert string to float: ")
    if name == "two_bad_tokens":
        assert new[2] == "could not convert string to float: 'first'"
    if name == "non_orthogonal":
        assert "Non-orthogonal lattice detected" in new[-2]


# ---------------------------------------------------------------- the conversion
def _fuzz_tokens(n, seed=20261029):
    """Tokens as cube writers print them: %13.5E (CRYSTAL), %.6E, %.17g and repr, over the whole
    double range (subnormals, both zeros, extremes)."""
    rng = random.Random(seed)
    fmts = ("%13.5E", "%.6E", "%.17g", None)
    out = []
    for i in range(n):
        r = rng.random()
        if r < 0.6:
            x = rng.gauss(0, 1) * 10 ** rng.uniform(-12, 4)
        elif r < 0.8:
            x = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]   # any double, nan/inf too
        elif r < 0.9:
            x = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(52)))[0]   # subnormals
        else:
            x = rng.choice((0.0, -0.0, 1e308, -1e308, 5e-324, 2.2250738585072014e-308))
        f = fmts[i % 4]
        out.append(repr(x) if f is None else (f % x).strip())
    return out


_ACCEPTED_ODD = ["1_000", "infinity", "-Infinity", "INF", "nan", "+nan", "-NaN", "1e5", "1E+400", "1e-400",
                 "00012", ".5", "5.", "+.5e-3", "1_0.0_1"]
_REJECTED = ["0x10", "1.0d0", "1.0D+00", "-3.272223981519-101", "*******", "1,0", "--1", "1e", "e5", ".", "nan1",
             "infinit", "1__0", "_1", "1_", "0b1", "1e5.0", "+-1", "inf1", "NaN(1)"]


def test_conversion_equals_float_bit_for_bit(isolated_dir):
    """np.fromiter(map(float, tokens)), the product's conversion, stores exactly float() of each
    token, and rejects what float() rejects with float()'s text and its first bad token; the same
    holds through the product's reader on a cube of these tokens (a future numpy whose handling
    drifted would fail here first)."""
    tokens = _fuzz_tokens(200_000) + _ACCEPTED_ODD
    want = struct.pack(f"<{len(tokens)}d", *map(float, tokens))
    got = np.fromiter(map(float, tokens), dtype=float, count=len(tokens))
    assert got.dtype == np.float64 and got.astype("<f8").tobytes() == want
    path = _write_cube(isolated_dir / "fuzz.cube", tokens, nvox=(len(tokens), 1, 1))
    _, new_vars, new = _check_read(path)
    assert new[0] == "ok" and new_vars["data"].astype("<f8").tobytes() == want
    for i, tok in enumerate(_REJECTED):
        with pytest.raises(ValueError) as a:
            float(tok)
        with pytest.raises(ValueError) as b:
            np.fromiter(map(float, ["1.0", tok, "y"]), dtype=float, count=3)
        assert str(a.value) == str(b.value)
        bad = _write_cube(isolated_dir / f"bad{i}.cube", _with(_vals(24), {13: tok, 20: "y"}))
        _, _, new = _check_read(bad)
        assert (new[1], new[2]) == (ValueError, str(a.value))


def test_chunk_size_constant():
    """The chunk size is one private constant (about 256 KB of text: a chunk's tokens stay far
    below the legacy list's memory; the tests shrink it to put chunk edges inside the data)."""
    assert E._CUBE_CHUNK_BYTES == 262144


# ---------------------------------------------------------------- repo files
@pytest.fixture(scope="module")
def suite_cubes(tmp_path_factory):
    """The example suite's cube folders, decompressed (lzma) with their siblings into a private
    folder (never into examples/)."""
    from helpers import new_isolated_dir
    root = new_isolated_dir(tmp_path_factory.mktemp("pf2b"))
    folders = {p.parent for p in SUITE.glob("**/*.CUBE.xz")}
    for folder in sorted(folders):
        dest = root / folder.relative_to(SUITE)
        dest.mkdir(parents=True)
        for src in sorted(folder.iterdir()):
            if src.is_file():
                name = src.name[:-3] if src.suffix == ".xz" else src.name
                data = src.read_bytes()
                (dest / name).write_bytes(lzma.decompress(data) if src.suffix == ".xz" else data)
    cubes = sorted(root.glob("**/*.CUBE"))
    assert len(cubes) == len(list(SUITE.glob("**/*.CUBE.xz"))) >= 14
    return cubes


def test_repo_cubes_agree(suite_cubes, capsys):
    d12 = _D12()
    for path in suite_cubes:
        old_vars, new_vars, new = _check_read(path)
        d12.add(path, old_vars, new_vars, new)
        _check_whole(path)
    with capsys.disabled():
        print("\n" + d12.report(f"{len(suite_cubes)} suite cubes"))
    assert d12.agree == len(suite_cubes)


def test_repo_cubes_gui_and_db_agree(suite_cubes):
    biggest = max(suite_cubes, key=lambda p: p.stat().st_size)
    molecule = next(p for p in suite_cubes if p.name.startswith("EC_") and p.name.endswith("_DENS.CUBE"))
    for path in (biggest, molecule):
        _check_gui_db(path)


# ---------------------------------------------------------------- the test/ corpus (bound read-only)
def _corpus_cubes():
    from helpers import require_corpus
    cubes = sorted(require_corpus().glob("ECH3POT3/*.CUBE"))
    if not cubes:
        pytest.skip("test/ECH3POT3 holds no cube (the corpus is not bound)")
    return cubes


def test_corpus_cubes_agree(capsys):
    cubes = _corpus_cubes()
    synthetic = sorted((CORPUS / "_synthetic_cubes").glob("*.cube"))
    d12 = _D12()
    for path in cubes + synthetic:
        old_vars, new_vars, new = _check_read(path)
        d12.add(path, old_vars, new_vars, new)
    for path in synthetic:
        _check_whole(path)
    with capsys.disabled():
        print(f"\nPF-2b parity: {len(cubes)} corpus cubes and {len(synthetic)} synthetic corpus cubes, "
              f"legacy == new\n" + d12.report(f"{len(cubes) + len(synthetic)} corpus cubes"))
    assert len(cubes) >= 220


def test_corpus_largest_cubes_gui_and_db_agree():
    cubes = _corpus_cubes()
    for path in sorted(cubes, key=lambda p: (-p.stat().st_size, p.name))[:3]:
        _check_gui_db(path)


# ---------------------------------------------------------------- peak memory (fresh processes)
_RSS_SCRIPT = """
import resource, sys
import numpy as np
from mace.plotting.engines import crystal_cubeviz_plotly as E


def hwm():
    # VmHWM is this process's own high-water mark (reset at exec); ru_maxrss can start at the
    # parent's resident size when the child was forked from a large pytest process
    try:
        with open("/proc/self/status") as f:
            return int(next(ln for ln in f if ln.startswith("VmHWM:")).split()[1])
    except (OSError, StopIteration):
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


ns = {"np": np, "E": E}
exec(sys.argv[3], ns)
fn = ns["_legacy_read_cube"] if sys.argv[2] == "legacy" else E.CubeFile.read_cube
c = ns["_bare"](sys.argv[1])
before = hwm()
fn(c)
print("RSS", before, hwm(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, c.data.size)
"""


def _peak_kb(path, which):
    """(high-water mark before the read, after it, ru_maxrss after it, values) in kB."""
    src = textwrap.dedent(inspect.getsource(_legacy_read_cube)) + "\n" + textwrap.dedent(inspect.getsource(_bare))
    proc = subprocess.run([sys.executable, "-c", _RSS_SCRIPT, str(path), which, src], capture_output=True,
                          text=True, env=minimal_env(PYTHONPATH=str(REPO_ROOT)), cwd=str(REPO_ROOT), timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RSS ")][-1]
    return tuple(int(x) for x in line.split()[1:])


def _peak_row(label, path):
    old, new = _peak_kb(path, "legacy"), _peak_kb(path, "new")
    assert old[3] == new[3]
    row = (f"  {label} ({Path(path).name}, {Path(path).stat().st_size / 1e6:.1f} MB): peak RSS legacy "
           f"{old[1] / 1024:.1f} MB, new {new[1] / 1024:.1f} MB (before the read {old[0] / 1024:.1f} / "
           f"{new[0] / 1024:.1f} MB; ru_maxrss {old[2] / 1024:.1f} / {new[2] / 1024:.1f} MB)")
    return old[1], new[1], row


def test_peak_memory(suite_cubes, isolated_dir, capsys):
    """New <= legacy on cubes of at least four chunks; a cube smaller than one chunk is printed only
    (it holds all its tokens at once)."""
    rows = ["\nPF-2b peak memory (VmHWM of a fresh process reading one cube):"]
    biggest = max(suite_cubes, key=lambda p: p.stat().st_size)
    old, new, row = _peak_row("(a) largest repo cube", biggest)
    rows.append(row)
    assert new <= old, row
    small = _write_cube(isolated_dir / "small.cube", _vals(12_000), nvox=(20, 20, 30))
    assert small.stat().st_size < 262144
    rows.append(_peak_row("(b) smaller than one chunk, printed only", small)[2])
    corpus = CORPUS / "ECH3POT3" / BIG
    if corpus.is_file():
        old, new, row = _peak_row("(c) largest corpus cube", corpus)
        rows.append(row)
        assert new <= old, row
    with capsys.disabled():
        print("\n".join(rows))


# ---------------------------------------------------------------- timings (printed, never asserted)
def _median(fn, n=5):
    fn()
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def _timings(path, volume_read=False):
    from mace.gui import volume
    rows = [("CubeFile.read_cube", _median(lambda: _legacy_read_cube(_bare(path))),
             _median(lambda: E.CubeFile.read_cube(_bare(path))))]
    if volume_read:
        def legacy_volume_read():
            with _legacy_reader():
                volume.read(str(path))
        rows.append(("gui.volume.read", _median(legacy_volume_read), _median(lambda: volume.read(str(path)))))
    return "\n".join(f"  {name}: legacy {a:.3f} s, new {b:.3f} s" for name, a, b in rows)


@pytest.mark.skipif(os.environ.get("MACE_PERF_TIMINGS") != "1", reason="timings only print with MACE_PERF_TIMINGS=1")
def test_print_timings(suite_cubes, capsys):
    big = max(suite_cubes, key=lambda p: p.stat().st_size)
    with contextlib.redirect_stdout(io.StringIO()):
        report = [f"\nPF-2b timings, median of 5 ({big.name}, {big.stat().st_size / 1e6:.1f} MB):", _timings(big)]
        corpus = CORPUS / "ECH3POT3" / BIG
        if corpus.is_file():
            report += [f"PF-2b timings, median of 5 ({corpus.name}, {corpus.stat().st_size / 1e6:.1f} MB):",
                       _timings(corpus, volume_read=True)]
    with capsys.disabled():
        print("\n".join(report))
