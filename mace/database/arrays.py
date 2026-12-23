"""Full arrays in materials.db: the property_arrays table (gate DBA, option a).

Extraction (CrystalPropertyExtractor.save_properties_to_database, the same code for
``mace analyze --extract-properties`` and the queue's completion callback) stores
what the GUI's readers read from a run's files, so the GUI and ``mace plotting``
can draw a run whose files are gone:

========== ==============================================================
class      arrays (NAMES) and the reader they are taken from
========== ==============================================================
band       BAND.DAT: mace.gui.results.band_raw (ipBANDS_V2.read_band_data)
dos        DOSS.DAT: mace.gui.results.dos_raw (ipDOS_V2.read_doss_columns)
f25        a fort.25's BAND or DOSS blocks where the run has no BAND.DAT or
           DOSS.DAT (results.f25_raw: the same readers)
coop       a COOP/COHP run's fort.25: each interaction's curve and the total
           DOS per spin (mace.plotting.f25.read_coop; stored_coop)
map        a 2D map run's fort.25 (ECHG, POTM): every MAPN block, its plane and
           what it holds (mace.gui.maps.read_f25 and map_kinds; stored_map)
xfac       an XFAC run's structure factors and CRYSTAL's XRD table, from its .out
           (mace.codes.crystal.properties.xfac.read_xfac; stored_xfac)
geometry   the final geometry of the .out (mace.gui.structures.read_out_frames)
opt_history energy, gradients, displacements and cell per optimization step
           (mace.utils.out_convergence.parse)
transport  SEEBECK/SIGMA/SIGMAS/KAPPA (T, mu) rows and the TDF
           (mace.utils.transport_plot.read_tensor/read_tdf's readers)
phonon     a phonon run's dispersion and DOS fort.25 (results.f25_raw)
modes      FREQ normal modes and eigenvectors (vibmode_viewer.Crystal23FreqParser)
spectra    IRSPEC.DAT and RAMSPEC.DAT (spectra_api.read_spectrum)
scf        the SCF cycles of every SCF of the run, SCFOUT.LOG included
           (out_convergence.parse)
cube       the run's <stem>_DENS/_POT/_SPIN.CUBE grids (CHARGE+POTENTIAL, SPIN;
           the extractor's rule, defs.charge_potential.cube_finder), as the cube
           engine's CubeFile reads them (stored_cube, stored_cubefile)
trajectory every frame of a LAMMPS run's dump and of a Quantum ESPRESSO relax's
           steps (lammps.read.dump_frames, qe.read stdout_steps), in frame
           blocks (store_frames, stored_frames)
========== ==============================================================

Another code's run (Quantum ESPRESSO, LAMMPS) stores its final geometry, its trajectory and, for
Quantum ESPRESSO, its relaxation and SCF history (qe_opt_history, qe_scf_history: their columns are
not CRYSTAL's) through its own store path (mace.codes.<code>.extract.store).

Each class can be switched off: ``[database] arrays`` in site.toml (default: all fifteen)
and ``mace analyze --extract-properties --arrays``.

A trajectory has no size limit: every frame is stored, compressed and exact ("6 b": "Always keep every
frame, no limit", Marcus Djokic, 2026-11-14). It is stored as consecutive frame blocks, each its own row
(``traj_positions`` for block 0, ``traj_positions.<k>`` after it), so no row nears SQLite's value limit
and a reader decodes only the blocks that hold the frames it wants.

One BLOB per array (DB_ARRAYS.md §5): the ``MDA1`` magic, a JSON header (precision,
filter, codec, shape, streams, the reader's unit conversion and the array's
attributes) and the streams, each delta-filtered along axis 0 on its integer bit
patterns, compressed together with lzma (XZ, preset 6). Precision ``qdec``: every
value as a decimal mantissa (int32 or int64) and a power of ten, one for the whole
array or one per value (int8). A reader that converts what the file prints (Hartree
to eV, a vacuum shift) has the conversion recorded in the header: the printed value
is recovered from the reader's float64 value and kept only when the conversion gives
that float64 value back bit for bit. An array qdec cannot hold is stored as float64
(``precision`` says which). ``decode`` returns the reader's values bit for bit.

The rows are invisible to every reader of the properties and property_blobs tables
(1.1.6 included); the array names are not property keys (mace.utils.property_keys).
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import lzma
import os
import re
import sqlite3
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

MAGIC = b"MDA1"
CODEC = "raw/delta/lzma-6"
QDEC, FLOAT64 = "qdec", "float64"
# the classes, in the order of the [database] arrays default (submission/site.py checks
# the same fifteen names without importing this module)
CLASSES = ("band", "dos", "f25", "coop", "map", "xfac", "geometry", "opt_history", "transport", "phonon", "modes", "spectra", "scf",
           "cube", "trajectory")
# the classes whose arrays are stored in blocks: <name>.<k> (k >= 1) is block k of the array <name>
BLOCKED = ("trajectory", "map")


class _Names(dict):
    """NAMES: ``get`` also answers a block's name ``<name>.<k>`` with its array's entry (the class readers
    look up by the stored name)."""

    def get(self, name, default=None):
        base = _block_base(name)
        return dict.get(self, base, default) if base is not None else default


def _block_base(name) -> Optional[str]:
    """The array name of a stored name: itself when it is one, ``<name>`` of a block ``<name>.<k>`` (k >= 1, a
    BLOCKED class), else None."""
    if not isinstance(name, str):
        return None
    if dict.__contains__(NAMES, name):
        return name
    base, dot, k = name.rpartition(".")
    if dot and k.isdigit() and k[0] != "0" and dict.__contains__(NAMES, base) and \
            dict.__getitem__(NAMES, base)[0] in BLOCKED:
        return base
    return None


def array_class(name) -> Optional[str]:
    """The class of a stored array name (a block's: its array's); None for a name extraction never writes."""
    base = _block_base(name)
    return dict.__getitem__(NAMES, base)[0] if base is not None else None


# every array name extraction writes: name -> (class, what it holds)
NAMES: Dict[str, Tuple[str, str]] = _Names()
for _prefix, _cls in (("band", "band"), ("f25_band", "f25"), ("phonon_band", "phonon")):
    NAMES.update({
        f"{_prefix}_k": (_cls, "k-path distance of each k point, per spin block (k, spin)"),
        f"{_prefix}_energies": (_cls, "energy of each band at each k point, eV (frequencies for a phonon run), "
                                      "per spin block (k, spin, band)"),
        f"{_prefix}_ticks": (_cls, "k-path distance of each high-symmetry point"),
    })
for _prefix, _cls in (("dos", "dos"), ("f25_dos", "f25"), ("phonon_dos", "phonon")):
    NAMES.update({
        f"{_prefix}_energy": (_cls, "energy of each point, eV, every spin block in file order"),
        f"{_prefix}_values": (_cls, "each projection's DOS (states/eV) at each point (point, projection), the "
                                    "total last"),
    })
NAMES.update({
    "coop_energy": ("coop", "energy of each point of a COOP/COHP run, eV from E_F (the interactions' names, the "
                            "spin layout and E_F in the header)"),
    "coop_values": ("coop", "COOP of each interaction (1/eV) and the total DOS (states/eV) last, per spin "
                            "(spin, interaction, point)"),
    "cohp_values": ("coop", "COHP of each interaction and the total DOS (states/eV) last, per spin "
                            "(spin, interaction, point)"),
    "map_values": ("map", "the values of a 2D map's MAPN block (ncol, nrow), Angstrom grid as printed; block k "
                          "of the run's fort.25 is map_values.<k> (k >= 1); the plane points A, B, C (Å), the grid "
                          "steps, the atoms, the cell and what the map holds in the attributes"),
    "xfac_factors": ("xfac", "an XFAC run's structure factors, the charge density's (ALPHA+BETA): per reflection h, k, l, "
                             "its reciprocal vector (bohr⁻¹, Cartesian), the real and imaginary part, |F| and the "
                             "multiplicity CRYSTAL prints (0: none printed); the cell and atoms in the attributes"),
    "xfac_spin_factors": ("xfac", "the spin density's structure factors (ALPHA-BETA) of a spin-polarized XFAC run, as "
                                  "xfac_factors"),
    "xfac_xrdspec": ("xfac", "CRYSTAL's XRD table (XRDSPEC): per reflection h, k, l, 2θ (°), d (Å), INT, INT-LP, "
                             "INT-LP-DW; the wavelength and B in the attributes"),
    "geometry_cell": ("geometry", "final lattice vectors, Å (rows a, b, c)"),
    "geometry_cart": ("geometry", "final Cartesian positions, Å"),
    "geometry_numbers": ("geometry", "atomic numbers"),
    "opt_history": ("opt_history", "per optimization step: point, E, E of its SCF, ΔE, gradients, "
                                   "displacements, a, b, c, α, β, γ, V (columns in the header)"),
    "transport_seebeck": ("transport", "Seebeck tensor diagonal against T and μ (rows T, μ, N, diagonal)"),
    "transport_sigma": ("transport", "conductivity tensor diagonal against T and μ"),
    "transport_sigmas": ("transport", "σS tensor diagonal against T and μ"),
    "transport_kappa": ("transport", "electronic thermal conductivity diagonal against T and μ"),
    "transport_tdf": ("transport", "transport distribution function diagonal against energy"),
    "modes_table": ("modes", "per normal mode: mode, frequency, degeneracy, imaginary, IR active, IR "
                             "intensity, Raman active, Raman intensity"),
    "modes_displacements": ("modes", "eigenvector of each mode, per atom (x, y, z) as printed"),
    "spectra_ir": ("spectra", "IRSPEC.DAT columns"),
    "spectra_raman": ("spectra", "RAMSPEC.DAT columns"),
    "scf_history": ("scf", "per SCF cycle: SCF index, point, cycle, E, ΔE"),
    "qe_opt_history": ("opt_history", "Quantum ESPRESSO: per converged SCF of a relaxation: SCF index, E (Ry), "
                                      "total force and SCF correction (Ry/bohr), P (kbar), as pw.x prints them "
                                      "(columns in the header)"),
    "qe_scf_history": ("scf", "Quantum ESPRESSO: per SCF iteration: SCF index, iteration, total energy (Ry), "
                              "estimated scf accuracy (Ry), as pw.x prints them (columns in the header)"),
    "traj_positions": ("trajectory", "Cartesian positions of every frame, Å (frame, atom, 3)"),
    "traj_cells": ("trajectory", "cell rows of every frame, Å (frame, 3, 3); NaN where the frame has none"),
    "traj_energies": ("trajectory", "energy of every frame as the file gives it, eV; NaN where it has none"),
    "traj_times": ("trajectory", "MD: the time of every frame, ps"),
    "traj_steps": ("trajectory", "the timestep (LAMMPS) or the frame's index in the file of every frame"),
    "traj_numbers": ("trajectory", "atomic numbers of the atoms (block 0 only)"),
})
# a run's cube files: (the file name token, the cube type, what it holds)
CUBE_TYPES = (("DENS", "density", "electron density, e/bohr³"), ("POT", "potential", "electrostatic potential, au"),
              ("SPIN", "spin", "spin density, e/bohr³"))
NAMES.update({f"cube_{kind}": ("cube", f"the run's <stem>_{token}.CUBE: the {what} grid (nx, ny, nz) as printed; "
                                       "its header (comments, origin, voxels, atoms) in the attributes")
              for token, kind, what in CUBE_TYPES})
# the per-block arrays of a trajectory, in the order they are written
TRAJ_ARRAYS = ("traj_positions", "traj_cells", "traj_energies", "traj_times", "traj_steps")
# the raw float64 bytes of one frame block's positions: a block decodes in well under a second (qdec decodes
# about 12 million values a second) and no row nears SQLite's value limit; a storage layout, not a cap
TRAJ_BLOCK_BYTES = 8 << 20

_P10 = np.array([10.0 ** k for k in range(23)])          # exact: 10**k is a float64 up to k = 22
_KS = list(range(0, 23)) + list(range(-1, -23, -1))
_MAX_MANTISSA = 2.0 ** 53


class Stored(NamedTuple):
    values: np.ndarray
    attrs: Dict[str, Any]
    precision: str
    bound: str


class Entry(NamedTuple):
    name: str
    values: Any
    attrs: Dict[str, Any]
    ops: Tuple[Tuple[str, float], ...]


# ------------------------------------------------------------------ the codec
def _uint(a: np.ndarray) -> np.ndarray:
    return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize])


def _delta(a: np.ndarray) -> np.ndarray:
    u = _uint(np.ascontiguousarray(a)).copy()
    if u.ndim and u.shape[0] > 1:
        u[1:] = u[1:] - u[:-1]                        # wraps: exact on the bit patterns
    return u.view(a.dtype)


def _undelta(a: np.ndarray) -> np.ndarray:
    u = _uint(np.ascontiguousarray(a))
    if u.ndim and u.shape[0] > 1:
        u = np.cumsum(u, axis=0, dtype=u.dtype)
    return u.view(a.dtype)


def _forward(x: np.ndarray, ops) -> np.ndarray:
    """The reader's conversion of the printed values, in its order (float64, IEEE)."""
    for op, c in ops:
        x = x * c if op == "mul" else x + c if op == "add" else x / c
    return x


def _inverse(v: np.ndarray, ops) -> np.ndarray:
    for op, c in reversed(ops):
        v = v / c if op == "mul" else v - c if op == "add" else v * c
    return v


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _uint(np.ascontiguousarray(a, dtype=np.float64)) == _uint(np.ascontiguousarray(b, dtype=np.float64))


def _scaled(m: np.ndarray, k) -> np.ndarray:
    """m x 10^-k with one exact power of ten per value from the table (k: one int or an array): m / 10^k,
    or m * 10^-k for a negative k, as the encoder checked them."""
    k = np.asarray(k)
    if k.ndim == 0:
        return m / _P10[int(k)] if k >= 0 else m * _P10[-int(k)]
    out = m / _P10[np.maximum(k, 0)]
    neg = k < 0
    if neg.any():
        out[neg] = m[neg] * _P10[-k[neg]]
    return out


def _decimals(v: np.ndarray, ops) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(m, k, negative zeros) with _forward(m x 10^-k) == v bit for bit for every value (each
    value's shortest such decimal, smallest k first), or None when a value has none."""
    x0 = _inverse(v, ops)
    n = v.size
    m = np.zeros(n, dtype=np.float64)
    k = np.zeros(n, dtype=np.int64)
    todo = np.arange(n)
    with np.errstate(all="ignore"):
        for kk in _KS:
            if not todo.size:
                break
            xs = x0[todo]
            mm = np.rint(xs * _P10[kk] if kk >= 0 else xs / _P10[-kk])
            back = mm / _P10[kk] if kk >= 0 else mm * _P10[-kk]
            back = np.where((mm == 0) & np.signbit(xs), -0.0, back)
            ok = np.isfinite(mm) & (np.abs(mm) <= _MAX_MANTISSA) & _same(_forward(back, ops), v[todo])
            m[todo[ok]], k[todo[ok]] = mm[ok], kk
            todo = todo[~ok]
    if todo.size:
        return None
    nz = np.flatnonzero((m == 0) & np.signbit(x0))
    return m, k, nz


def _digits(m: np.ndarray) -> np.ndarray:
    """The number of decimal digits of each |m| (1 for 0)."""
    a = np.abs(m)
    d = np.ones(a.shape, dtype=np.int64)
    for p in range(1, 17):
        d += a >= _P10[p]
    return d


def _main_streams(m: np.ndarray, k, shape) -> List[Tuple[str, np.ndarray]]:
    big = np.max(np.abs(m), initial=0.0)
    out = [("m", m.astype("<i4" if big < 2 ** 31 else "<i8").reshape(shape))]
    if k is not None:
        out.append(("e", np.asarray(k).astype("<i1").reshape(shape)))
    return out


def _qdec_streams(v: np.ndarray, ops, shape) -> Optional[Tuple[List[Tuple[str, np.ndarray]], Dict[str, Any]]]:
    """qdec's streams of ``v``: the decimal mantissas with one power of ten for the array (a fixed-point
    print) or one per value (an E-format print: the mantissas padded to the array's most significant
    digits, as CRYSTAL prints them, else each value's shortest), whichever compresses best."""
    flat = v.ravel()
    finite = np.isfinite(flat)
    extra: List[Tuple[str, np.ndarray]] = []
    work = np.where(finite, flat, 0.0)
    if not finite.all():                                  # NaN and infinities: as they are, by index
        idx = np.flatnonzero(~finite)
        extra += [("sp_i", idx.astype("<i8")), ("sp_v", flat[idx].astype("<f8"))]
        work = work.copy()
        work[idx] = _forward(np.zeros(idx.size), ops)     # a placeholder that converts exactly
    got = _decimals(work, ops)
    if got is None:
        return None
    m, k, nz = got
    if nz.size:
        extra.append(("nz", nz.astype("<i8")))

    def exact(mm, kk) -> bool:
        if not np.all(np.abs(mm) <= _MAX_MANTISSA) or np.any(np.abs(kk) > 22):
            return False
        back = _scaled(mm, kk)
        back[nz] = -0.0
        return bool(_same(_forward(back, ops), work).all())

    cands = [(_main_streams(m, k, shape), {"k": "each"})]
    if k.size:
        kmax = int(k.max())
        with np.errstate(all="ignore"):
            fixed = np.rint(_inverse(work, ops) * _P10[kmax]) if 0 <= kmax <= 22 else None
        if fixed is not None and exact(fixed, kmax):
            cands.append((_main_streams(fixed, None, shape), {"k": kmax}))
        nd = _digits(m)
        nonzero = m != 0
        if nonzero.any():
            n = int(nd[nonzero].max())
            kn = np.where(nonzero, n - nd + k, int(np.bincount(np.clip(n - nd + k, 0, 22)[nonzero]).argmax()))
            mn = m * _P10[np.clip(n - nd, 0, 16)]
            if exact(mn, kn):
                cands.append((_main_streams(mn, kn, shape), {"k": "each"}))
    if len(cands) > 1:                      # the smallest after the filter (zlib level 1 as the yardstick)
        size = [len(zlib.compress(b"".join(_delta(x).tobytes() for _, x in c[0]), 1)) for c in cands]
        cands = [cands[int(np.argmin(size))]]
    main, q = cands[0]
    return main + extra, q


def _plain(obj):
    """numpy scalars and arrays in an attribute: their Python values."""
    if isinstance(obj, (np.generic, np.ndarray)):
        return obj.tolist()
    raise TypeError(f"{type(obj).__name__} is not JSON")


def encode(values, ops: Sequence[Tuple[str, float]] = (), attrs: Optional[Dict[str, Any]] = None
           ) -> Tuple[bytes, str]:
    """(BLOB, precision) of an array of the reader's values. ``ops``: the reader's conversion of the
    printed values, e.g. (("mul", HARTREE_TO_EV), ("add", shift)); tried as given, then without."""
    a = np.asarray(values)
    if a.dtype.kind in "iub":
        dtype, shape = "int64", list(a.shape)
        streams = [("m", np.ascontiguousarray(a, dtype="<i8"))]
        precision, q, used = QDEC, {"k": 0}, ()
    else:
        dtype = "float64"
        v = np.ascontiguousarray(a, dtype=np.float64)
        shape = list(v.shape)
        got, used = None, ()
        for cand in ((tuple(ops), ()) if ops else ((),)):
            got = _qdec_streams(v, cand, v.shape)
            if got is not None:
                used = cand
                break
        if got is None:
            precision, q, streams = FLOAT64, {}, [("v", v.astype("<f8"))]
        else:
            precision, (streams, q) = QDEC, got
    head = {"p": precision, "q": q, "f": "delta", "c": "lzma-6", "dtype": dtype, "shape": shape,
            "ops": [[op, float(c)] for op, c in used], "attrs": attrs or {},
            "s": [[n, s.dtype.str, list(s.shape)] for n, s in streams]}
    body = lzma.compress(b"".join(_delta(s).tobytes() for _, s in streams), format=lzma.FORMAT_XZ, preset=6)
    h = json.dumps(head, separators=(",", ":"), sort_keys=True, ensure_ascii=False, default=_plain).encode()
    return MAGIC + len(h).to_bytes(4, "little") + h + body, precision


def header(blob: bytes) -> Dict[str, Any]:
    if bytes(blob[:4]) != MAGIC:
        raise ValueError("not a MACE array (no MDA1 header)")
    n = int.from_bytes(blob[4:8], "little")
    return json.loads(bytes(blob[8:8 + n]))


def decode(blob: bytes, printed: bool = False) -> np.ndarray:
    """The array a BLOB holds: the reader's float64 (or int64) values; ``printed``: the values before
    the reader's conversion (what the file prints)."""
    head = header(blob)
    if head.get("c") != "lzma-6" or head.get("f") != "delta":
        raise ValueError(f"unknown array codec {head.get('f')}/{head.get('c')}")
    body = lzma.decompress(bytes(blob[8 + int.from_bytes(blob[4:8], "little"):]))
    streams, pos = {}, 0
    for name, dt, shp in head["s"]:
        dt = np.dtype(dt)
        if dt.kind not in "iuf":
            raise ValueError(f"refused stream dtype {dt}")
        nb = dt.itemsize * int(np.prod(shp, dtype=np.int64))
        streams[name] = _undelta(np.frombuffer(body[pos:pos + nb], dtype=dt).reshape(shp))
        pos += nb
    shape = tuple(head["shape"])
    if head["dtype"] == "int64":
        return streams["m"].astype(np.int64).reshape(shape)
    if head["p"] == FLOAT64:
        return streams["v"].astype(np.float64).reshape(shape)
    m = streams["m"].astype(np.float64).ravel()
    k = head["q"]["k"]
    x = _scaled(m, streams["e"].astype(np.int64).ravel() if k == "each" else k)
    if "nz" in streams:
        x[streams["nz"]] = -0.0
    ops = [tuple(o) for o in head["ops"]]
    out = x if printed else _forward(x, ops)
    if "sp_i" in streams:
        out = out.copy()
        out[streams["sp_i"]] = streams["sp_v"]
    return out.reshape(shape)


def sha256_of(values) -> str:
    a = np.asarray(values)
    a = np.ascontiguousarray(a, dtype="<i8" if a.dtype.kind in "iub" else "<f8")
    return hashlib.sha256(a.tobytes()).hexdigest()


# ------------------------------------------------------------------ the class switches
def parse_classes(value) -> Tuple[str, ...]:
    """The classes of ``all``, ``none``, ``band,dos`` or a list of names (site key, --arrays)."""
    if value is None:
        return CLASSES
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "all":
            return CLASSES
        if text in ("none", ""):
            return ()
        value = [x.strip() for x in text.split(",") if x.strip()]
    names = list(value)
    bad = [x for x in names if x not in CLASSES]
    if bad:
        raise ValueError(f"unknown array class {', '.join(map(str, bad))}: the classes are {', '.join(CLASSES)} "
                         "(or all, none)")
    return tuple(c for c in CLASSES if c in names)


#: the classes of this build (mace analyze --arrays), for every code's store path; None: not given
BUILD_CLASSES = None


def enabled_classes(override=None) -> Tuple[str, ...]:
    """The classes extraction stores: ``override`` (mace analyze --arrays) when given, else this build's
    BUILD_CLASSES, else site.toml's [database] arrays, else every class."""
    if override is None:
        override = BUILD_CLASSES
    if override is not None:
        return parse_classes(override)
    from mace.submission import site
    try:
        s = site.load()
    except site.SiteConfigError as e:
        print(f"⚠️  site settings: {e}; every array class is stored")
        return CLASSES
    return CLASSES if s.db_arrays is None else parse_classes(list(s.db_arrays))


# ------------------------------------------------------------------ rows
def has_table(conn) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'property_arrays'").fetchone() \
        is not None


def store(conn, material_id: str, calc_id: Optional[str], name: str, values, attrs: Optional[Dict[str, Any]] = None,
          ops: Sequence[Tuple[str, float]] = ()) -> str:
    """Write (or replace) one array row; returns its precision. ``name``: a NAMES key, or ``<key>.<k>`` (k >= 1)
    for block k of an array of a BLOCKED class (the trajectory's)."""
    row = _encoded(name, values, attrs, ops)
    _insert(conn, material_id, calc_id, row)
    return row[3]


def _encoded(name: str, values, attrs=None, ops=()) -> Tuple:
    """(name, dtype, shape, precision, class, sha256, BLOB) of one array: the CPU work of a row, done before a
    transaction is opened (store_frames)."""
    cls = array_class(name)
    if cls is None:
        raise KeyError(f"{name} is not an array name (mace.database.arrays.NAMES)")
    a = np.asarray(values)
    blob, precision = encode(a, ops, attrs)
    return (name, "int64" if a.dtype.kind in "iub" else "float64", json.dumps(list(a.shape)), precision, cls,
            sha256_of(a), blob)


def _insert(conn, material_id: str, calc_id: Optional[str], row: Tuple) -> None:
    name, dtype, shape, precision, cls, sha, blob = row
    conn.execute("DELETE FROM property_arrays WHERE material_id = ? AND ifnull(calc_id, '') = ifnull(?, '') "
                 "AND property_name = ?", (material_id, calc_id, name))
    conn.execute("INSERT INTO property_arrays (material_id, calc_id, property_name, dtype, shape, codec, precision, "
                 "bound, sha256, data) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                 (material_id, calc_id, name, dtype, shape, CODEC, precision, cls, sha, sqlite3.Binary(blob)))


#: the calculation ``only`` names, for this thread and request
_ONLY: contextvars.ContextVar = contextvars.ContextVar("mace_arrays_only", default=None)


@contextlib.contextmanager
def only(calc_id: str):
    """Within it the readers of stored data (``reader_data``, ``stored_transport``, ``stored_modes``...) read the
    calculation ``calc_id``, whatever folder the path they are given names, and a stored file name counts by its last
    part: for a run whose recorded path may not be opened (the GUI's ``db/x/plot``)."""
    token = _ONLY.set(calc_id)
    try:
        yield
    finally:
        _ONLY.reset(token)


def bare_name(name) -> str:
    """The last part of a stored file name (a file of the run's folder has no other)."""
    last = str(name).replace("\\", "/").rsplit("/", 1)[-1].replace("\0", "")
    return last if last not in ("", ".", "..") else "data"


def _calc_for(conn, out: Path, base: Path) -> Optional[str]:
    """The calculation whose output is ``out``, or the one ``only`` names."""
    from mace.utils import db_build
    return _ONLY.get() or db_build.calc_for_output(conn, out, base)


def load(conn, calc_id: Optional[str], name: str, material_id: Optional[str] = None) -> Optional[Stored]:
    """One stored array of a calculation (``calc_id`` None: the untracked row of ``material_id``),
    checked against its sha256; None when there is none."""
    if calc_id is not None:
        row = conn.execute("SELECT data, precision, bound, sha256 FROM property_arrays WHERE calc_id = ? AND "
                           "property_name = ? ORDER BY array_id DESC LIMIT 1", (calc_id, name)).fetchone()
    else:
        row = conn.execute("SELECT data, precision, bound, sha256 FROM property_arrays WHERE calc_id IS NULL AND "
                           "material_id = ? AND property_name = ? ORDER BY array_id DESC LIMIT 1",
                           (material_id, name)).fetchone()
    if row is None:
        return None
    blob, precision, bound, sha = row
    values = decode(blob)
    if sha and sha256_of(values) != sha:
        raise ValueError(f"the stored {name} array of {calc_id or material_id} does not match its checksum")
    attrs = header(blob).get("attrs") or {}
    if _ONLY.get() and attrs.get("file"):
        attrs["file"] = bare_name(attrs["file"])
    return Stored(values, attrs, precision, bound)


def stored_names(conn, calc_id: str) -> List[str]:
    return [r[0] for r in conn.execute("SELECT property_name FROM property_arrays WHERE calc_id = ? "
                                       "ORDER BY property_name", (calc_id,))]


# ------------------------------------------------------------------ what extraction stores
def _hartree():
    from mace.constants import HARTREE_TO_EV
    return HARTREE_TO_EV


def _band_entries(prefix: str, raw: Dict[str, Any], file_name: str, extra=None) -> List[Entry]:
    """band_raw's arrays: the alpha and (when the file has one) beta blocks side by side, so one
    stream holds both (a non-magnetic run's beta block repeats alpha's)."""
    H = _hartree()
    beta = bool(np.any(raw["Eb"]) or np.any(raw["Bb"]))      # read_band_data leaves an unread beta block 0.0
    # read_band_data: ((E_file * H) + Fermi correction) + vacuum shift, in that order
    ops = (("mul", H), ("add", raw["shift_ev"]), ("add", raw["maxV"]))
    attrs = {"file": file_name, "maxV": raw["maxV"], "labels": list(raw["labels"]), "domain": raw["domain"],
             "vacuum": raw["vacuum"], "has_potc": raw["has_potc"], "homo": raw["homo"],
             "fermi_note": raw["fermi_note"], **(extra or {})}
    k = np.stack([raw["E"], raw["Eb"]] if beta else [raw["E"]], axis=1)
    e = np.stack([raw["B"], raw["Bb"]] if beta else [raw["B"]], axis=1)
    return [Entry(f"{prefix}_k", k, {}, ()), Entry(f"{prefix}_energies", e, attrs, ops),
            Entry(f"{prefix}_ticks", np.asarray(raw["ticks"], dtype=float), {}, ())]


def _dos_entries(prefix: str, raw: Dict[str, Any], file_name: str, extra=None) -> List[Entry]:
    H = _hartree()
    cols = raw["cols"]
    attrs = {"file": file_name, "maxV": raw["maxV"], "nspin": raw["nspin"], "labels": list(raw["labels"]),
             "domain": raw["domain"], "vacuum": raw["vacuum"], "has_potc": raw["has_potc"], "homo": raw["homo"],
             "reach_note": raw["reach_note"], **(extra or {})}
    # read_doss_columns: energy * H + vacuum shift; each projection / H
    return [Entry(f"{prefix}_energy", np.asarray(cols[0], dtype=float), {}, (("mul", H), ("add", raw["maxV"]))),
            Entry(f"{prefix}_values", np.asarray(cols[1:], dtype=float).T, attrs, (("div", H),))]


def _own_dat(out: Path, kind: str) -> Optional[Path]:
    """The extractor's rule for a run's BAND.DAT/DOSS.DAT: DAT beside it, else <stem>.DAT."""
    for p in (out.parent / f"{kind}.DAT", out.parent / f"{out.stem}.{kind}.DAT"):
        if p.is_file():
            return p
    return None


def _run_f25(out: Path) -> Optional[Path]:
    for p in (out.parent / f"{out.stem}.f25", out.parent / f"{out.stem}.fort.25"):
        if p.is_file():
            return p
    return None


def _dats(out: Path, content: str) -> Dict[str, Optional[Path]]:
    """The run's own BAND.DAT (a BAND run) and DOSS.DAT (a DOSS run)."""
    from mace.utils.calc_detection import is_band_output, is_doss_output
    return {"band": _own_dat(out, "BAND") if is_band_output(content) else None,
            "dos": _own_dat(out, "DOSS") if is_doss_output(content) else None}


def _collect_dat(out: Path, content: str, kind: str) -> List[Entry]:
    from mace.gui import results
    dat = _dats(out, content)[kind]
    if dat is None:
        return []
    if kind == "band":
        return _band_entries("band", results.band_raw(dat), dat.name)
    return _dos_entries("dos", results.dos_raw(dat), dat.name)


def _collect_f25(out: Path, content: str, classes) -> List[Entry]:
    """The run's fort.25 (<stem>.f25): a phonon run's (class phonon), or an electronic run's
    where it has no BAND.DAT or DOSS.DAT of the same kind (class f25: DB_ARRAYS.md §6, a fort.25
    repeats its DAT). One kind per file, the one the GUI opens it as."""
    from mace.gui import results
    from mace.plotting import f25 as F
    f25 = _run_f25(out)
    if f25 is None:
        return []
    info = F.describe(f25, "auto")
    kind = {"BAND": "band", "DOSS": "dos"}.get(info.get("kind"))
    cls = "phonon" if info.get("domain") == "phonon" else "f25"
    if kind is None or cls not in classes or (cls == "f25" and _dats(out, content)[kind] is not None):
        return []
    raw = results.f25_raw(f25, kind)
    extra = {"f25_note": raw["f25_note"], "n_runs": raw["n_runs"]}
    return (_band_entries if kind == "band" else _dos_entries)(f"{cls}_{kind}", raw, f25.name, extra)


# the arrays of read_coop's quantities
_COOP_ARRAYS = {"COOP": "coop_values", "COHP": "cohp_values"}


def _collect_coop(out: Path, content: str) -> List[Entry]:
    """A COOP/COHP run's fort.25 (<stem>.f25) as the one reader gives it (mace.plotting.f25.read_coop): the
    energies, and per quantity the interactions' curves with the total DOS last, per spin."""
    from mace.codes.crystal.detect import is_coop_output
    f25 = _run_f25(out)
    if f25 is None or not is_coop_output(content):
        return []
    from mace.plotting import f25 as F
    data = F.read_coop(f25)
    attrs = {"file": f25.name, "labels": list(data["labels"]), "spin": bool(data["spin"]),
             "fermi_ev": data["fermi_ev"], "quantities": sorted(data["quantities"]), "units": dict(data["units"])}
    found = [Entry("coop_energy", np.asarray(data["energy_ev"], dtype=float), attrs, ())]
    for kind, name in _COOP_ARRAYS.items():
        q = data["quantities"].get(kind)
        if q is None:
            continue
        spins = [q["alpha"] + [q["dos_alpha"]]] + ([q["beta"] + [q["dos_beta"]]] if data["spin"] else [])
        found.append(Entry(name, np.asarray(spins, dtype=float), {"file": f25.name}, ()))
    return found


def stored_coop(path, db=None) -> Optional[Dict[str, Any]]:
    """read_coop's data of the COOP/COHP fort.25 ``path`` (``<stem>.f25``) as materials.db stored it, for when
    the file is gone: the same arrays bit for bit; None when it stores none for this file."""
    path = Path(path)
    stem = path.name[: -len(".fort.25")] if path.name.lower().endswith(".fort.25") else path.stem
    conn, calc_id = _run_conn(path.with_name(stem + ".out"), db)
    if conn is None:
        return None
    try:
        energy = load(conn, calc_id, "coop_energy")
        if energy is None or energy.attrs.get("file") != path.name:
            return None
        a = energy.attrs
        data: Dict[str, Any] = {"quantities": {}, "units": dict(a["units"]), "fermi_ev": a["fermi_ev"],
                                "spin": bool(a["spin"]), "labels": list(a["labels"]),
                                "energy_ev": energy.values.tolist()}
        for kind, name in _COOP_ARRAYS.items():
            got = load(conn, calc_id, name)
            if got is None:
                continue
            v = got.values
            data["quantities"][kind] = {
                "alpha": v[0, :-1].tolist(), "beta": v[1, :-1].tolist() if a["spin"] else None,
                "dos_alpha": v[0, -1].tolist(), "dos_beta": v[1, -1].tolist() if a["spin"] else None}
    finally:
        conn.close()
    return data if data["quantities"] else None


# what read_f25 gives per block besides its values, kept in the attributes
_MAP_META = ("nrow", "ncol", "dx", "dy", "cosxy", "A", "B", "C", "ldim", "atoms", "cell", "ihferm")


def _collect_map(out: Path, content: str) -> List[Entry]:
    """A 2D map run's fort.25 (<stem>.f25: ECHG, POTM) as the GUI's reader gives it (mace.gui.maps.read_f25),
    one array per MAPN block with what the properties output says it holds (maps.map_kinds)."""
    from mace.utils.calc_detection import is_charge_potential_output
    f25 = _run_f25(out)
    if f25 is None or not is_charge_potential_output(content):
        return []
    from mace.plotting import f25 as F
    if "MAPN" not in F.file_kinds(f25):
        return []
    from mace.gui import maps
    blocks = maps.read_f25(f25)
    kinds = maps.map_kinds(f25)
    found = []
    for k, b in enumerate(blocks):
        attrs = {key: b[key] for key in _MAP_META}
        attrs.update(file=f25.name, block=k, n_blocks=len(blocks), kind=kinds[k] if k < len(kinds) else None)
        found.append(Entry("map_values" if k == 0 else f"map_values.{k}", np.asarray(b["values"], dtype=float),
                           attrs, ()))
    return found


def stored_map(path, db=None) -> Optional[Dict[str, Any]]:
    """read_f25's blocks and map_kinds' list of the fort.25 ``path`` (``<stem>.f25``) as materials.db stored them,
    for when the file is gone: {"blocks", "kinds"}, the values bit for bit; None when it stores none for it."""
    path = Path(path)
    stem = path.name[: -len(".f25")] if path.name.lower().endswith(".f25") else path.stem
    conn, calc_id = _run_conn(path.with_name(stem + ".out"), db)
    if conn is None:
        return None
    try:
        first = load(conn, calc_id, "map_values")
        if first is None or first.attrs.get("file") != path.name:
            return None
        got = [first] + [load(conn, calc_id, f"map_values.{k}") for k in range(1, int(first.attrs["n_blocks"]))]
    finally:
        conn.close()
    if any(g is None for g in got):
        return None
    blocks, kinds = [], []
    for g in got:
        b = {key: g.attrs[key] for key in _MAP_META}
        b["values"] = g.values.tolist()
        blocks.append(b)
        if g.attrs.get("kind") is not None:
            kinds.append(dict(g.attrs["kind"]))
    return {"blocks": blocks, "kinds": kinds if len(kinds) == len(blocks) else []}


def _factor_rows(rows) -> np.ndarray:
    return np.asarray([r["hkl"] + r["k_bohr"] + [r["re"], r["im"], r["F"], r["multiplicity"] or 0] for r in rows],
                      dtype=float).reshape(-1, 10)


def _collect_xfac(out: Path, content: str) -> List[Entry]:
    """An XFAC run's tables (its .out: mace.codes.crystal.properties.xfac.read_xfac, the one reader)."""
    from mace.codes.crystal.detect import is_xfac_output
    if not is_xfac_output(content):
        return []
    from mace.codes.crystal.properties import xfac as X
    data = X.read_xfac(text=content)
    geo = X.run_structure(out, data)            # the parent SCF's precise geometry when it is the run's
    attrs = {"file": out.name, "indices": data["indices"], "f000": data["f000"], "cell": geo["cell"],
             "atoms": geo["atoms"], "header_cell": data["cell"], "header_atoms": data["atoms"]}
    found = [Entry("xfac_factors", _factor_rows(data["factors"]), attrs, ())]
    if data["spin_factors"]:
        found.append(Entry("xfac_spin_factors", _factor_rows(data["spin_factors"]), {"file": out.name}, ()))
    x = data["xrdspec"]
    if x and x["rows"]:
        found.append(Entry("xfac_xrdspec", np.asarray([r["hkl"] + [r["two_theta"], r["d"], r["int"], r["int_lp"],
                                                                    r["int_lp_dw"]] for r in x["rows"]], dtype=float),
                           {"file": out.name, "wavelength": x["wavelength"], "b": x["b"]}, ()))
    return found


def _unrows(v: np.ndarray) -> List[Dict[str, Any]]:
    return [{"hkl": [int(r[0]), int(r[1]), int(r[2])], "k_bohr": [float(r[3]), float(r[4]), float(r[5])],
             "re": float(r[6]), "im": float(r[7]), "F": float(r[8]), "multiplicity": int(r[9]) or None}
            for r in np.asarray(v).reshape(-1, 10)]


def stored_xfac(out, db=None) -> Optional[Dict[str, Any]]:
    """read_xfac's data of the XFAC output ``out`` as materials.db stored it, for when the file is gone (the
    same values); None when it stores none for it."""
    out = Path(out)
    conn, calc_id = _run_conn(out, db)
    if conn is None:
        return None
    try:
        f = load(conn, calc_id, "xfac_factors")
        if f is None or f.attrs.get("file") != out.name:
            return None
        spin = load(conn, calc_id, "xfac_spin_factors")
        xrd = load(conn, calc_id, "xfac_xrdspec")
    finally:
        conn.close()
    a = f.attrs
    data = {"indices": a["indices"], "factors": _unrows(f.values), "spin_factors": _unrows(spin.values) if spin else None,
            "f000": a["f000"], "cell": a.get("header_cell", a["cell"]), "atoms": a.get("header_atoms", a["atoms"]),
            "xrdspec": None, "geometry": {"cell": a["cell"], "atoms": a["atoms"]}}
    if xrd is not None:
        data["xrdspec"] = {"wavelength": xrd.attrs["wavelength"], "b": xrd.attrs["b"],
                           "rows": [{"hkl": [int(r[0]), int(r[1]), int(r[2])], "two_theta": float(r[3]),
                                     "d": float(r[4]), "int": float(r[5]), "int_lp": float(r[6]),
                                     "int_lp_dw": float(r[7])} for r in xrd.values]}
    return data


def _collect_geometry(out: Path) -> List[Entry]:
    from mace.gui import structures
    data = structures.read_out_frames(out)
    if not data["frames"]:
        return []
    f = data["frames"][-1]
    s = f["structure"]
    attrs = {"file": out.name, "label": f["label"], "energy_au": f["energy_au"], "pbc": [bool(x) for x in s["pbc"]],
             "dimensionality": data["dimensionality"], "n_frames": len(data["frames"])}
    return [Entry("geometry_cell", np.asarray(s["cell"], dtype=float), attrs, ()),
            Entry("geometry_cart", np.asarray(s["cart"], dtype=float), {}, ()),
            Entry("geometry_numbers", np.asarray(s["numbers"], dtype=np.int64), {}, ())]


_OPT_COLUMNS = ("point", "energy_au", "energy_scf_au", "de_printed", "max_grad", "rms_grad", "max_disp", "rms_disp")
_CELL_COLUMNS = ("a", "b", "c", "alpha", "beta", "gamma", "volume")


def _num(v) -> float:
    return float("nan") if v is None else float(v)


def _collect_convergence(out: Path, classes) -> List[Entry]:
    from mace.utils import out_convergence as oc
    res = oc.parse(out)
    found: List[Entry] = []
    pts = res.get("points") or []
    if "opt_history" in classes and res.get("is_opt") and pts:
        rows = [[_num(p.get(c)) for c in _OPT_COLUMNS] + [_num((p.get("cell") or {}).get(c)) for c in _CELL_COLUMNS]
                for p in pts]
        end = (res.get("opt") or {}).get("end") or {}
        found.append(Entry("opt_history", np.asarray(rows, dtype=float),
                           {"file": out.name, "columns": list(_OPT_COLUMNS + _CELL_COLUMNS),
                            "units": {"energy": "Ha", "gradient": res.get("gradient_units"),
                                      "displacement": res.get("displacement_units"), "cell": "Å, degrees, Å³"},
                            "end": end.get("reason")}, ()))
    blocks = [b for b in (res.get("scf") or {}).get("detail") or [] if b.get("cycles")]
    if "scf" in classes and blocks:
        rows = [[float(i), _num(b.get("point")), _num(c.get("cyc")), _num(c.get("etot")), _num(c.get("detot"))]
                for i, b in enumerate(blocks) for c in b["cycles"]]
        found.append(Entry("scf_history", np.asarray(rows, dtype=float),
                           {"file": out.name, "columns": ["scf", "point", "cycle", "energy_au", "delta_e_au"],
                            "ended": [b.get("ended") for b in blocks],
                            "scfout": bool((res.get("scf") or {}).get("scfout"))}, ()))
    return found


def _transport_entry(path: Path, q: str) -> Optional[Entry]:
    from mace.utils import transport_plot as TP
    if q == "TDF":
        d = TP.read_tdf(path)
        axes = list(d["axes"])
        if not len(d["energy"]):
            return None
        table = np.column_stack([d["energy"]] + [d["diag"][a] for a in axes])
        attrs = {"file": path.name, "axes": axes, "columns": ["energy"] + axes}
    else:
        d = TP.read_tensor(path)
        axes = list(d["axes"])
        rows = [[b["T"], mu, n] + [b["diag"][a][i] for a in axes]
                for b in d["blocks"] for i, (mu, n) in enumerate(zip(b["mu"], b["n"]))]
        if not rows:
            return None
        table = rows
        attrs = {"file": path.name, "axes": axes, "unit": d["unit"], "columns": ["T", "mu", "n"] + axes,
                 "volumes": {str(k): v for k, v in (d.get("volumes") or {}).items()}}
    return Entry(f"transport_{q.lower()}", np.asarray(table, dtype=float), attrs, ())


def _collect_transport(out: Path, say=print) -> List[Entry]:
    """The run's SEEBECK, SIGMA, SIGMAS, KAPPA and TDF files (<stem>.<KIND>.dat, any case), each
    by the transport plot's reader (the extractor's rows: an open-shell file's spins summed)."""
    from mace.utils import transport_plot as TP
    files = {}
    for name in sorted(os.listdir(out.parent)):
        m = TP.NAME_RE.match(name)
        if m and m.group("stem") == out.stem:
            files.setdefault(m.group("q").upper(), out.parent / name)
    found: List[Entry] = []
    for q, path in sorted(files.items()):
        try:
            e = _transport_entry(path, q)
        except READ_ERRORS as exc:
            say(f"⚠️  {path.name}: not stored in the database ({type(exc).__name__}: {exc})")
            continue
        if e is not None:
            found.append(e)
    return found


_MODE_COLUMNS = ("mode", "freq", "degeneracy", "imaginary", "ir_active", "ir_intens", "raman_active", "raman_intens")


def _collect_modes(out: Path) -> List[Entry]:
    from mace.plotting.detect import is_freq_output
    if not is_freq_output(str(out)):
        return []
    from mace.plotting.engines.vibmode_viewer import Crystal23FreqParser
    p = Crystal23FreqParser(str(out))
    if not p.modes:
        return []
    table = np.asarray([[_num(m.get(c)) for c in _MODE_COLUMNS] for m in p.modes], dtype=float)
    found = [Entry("modes_table", table, {"file": out.name, "columns": list(_MODE_COLUMNS),
                                          "irreps": [m.get("irrep") for m in p.modes],
                                          "atoms": [list(a) for a in p.atoms]}, ())]
    ids = sorted(p.displacements)
    if ids:
        disp = np.asarray([np.asarray(p.displacements[k], dtype=float) for k in ids], dtype=float)
        found.append(Entry("modes_displacements", disp, {"modes": ids}, ()))
    return found


_SPECTRA = (("ir", ("_IRSPEC.DAT", ".IRSPEC.DAT")), ("raman", ("_RAMSPEC.DAT", ".RAMSPEC.DAT")))


def _collect_spectra(out: Path) -> List[Entry]:
    from mace.plotting.handlers.spectra_api import read_spectrum
    found: List[Entry] = []
    for kind, tails in _SPECTRA:
        path = next((out.parent / f"{out.stem}{t}" for t in tails if (out.parent / f"{out.stem}{t}").is_file()), None)
        if path is None:
            continue
        data = read_spectrum(str(path))
        if data.size and data.ndim == 2:
            found.append(Entry(f"spectra_{kind}", data, {"file": path.name}, ()))
    return found


def _cube_engine():
    from mace.plotting.engines import crystal_cubeviz_plotly as E
    return E


def _collect_cubes(out: Path) -> List[Entry]:
    """The run's <stem>_DENS/_POT/_SPIN.CUBE (the extractor's rule, defs.charge_potential.cube_finder), each read
    by the cube engine's CubeFile (no vacuum crop: the grid as printed) and stored whole, undecimated."""
    import contextlib
    import io
    from mace.properties.defs.charge_potential import cube_finder
    found: List[Entry] = []
    for token, kind, _ in CUBE_TYPES:
        path = cube_finder(token)(out)
        if path is None:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            c = _cube_engine().CubeFile(str(path), skip_vacuum_detection=True)
        many = getattr(c, "data_all", None) is not None
        attrs = {"file": path.name, "type": kind, "comment1": c.comment1, "comment2": c.comment2,
                 "natoms": int(c.natoms), "origin": [float(x) for x in c.origin],
                 "nvoxels": [int(x) for x in c.nvoxels], "voxel_vectors": np.asarray(c.voxel_vectors, float).tolist(),
                 "numbers": [int(z) for z in c.atomic_numbers],
                 "positions": [[float(x) for x in p] for p in c.atomic_positions],
                 "n_datasets": int(getattr(c, "n_datasets", 1)), "dataset_ids": list(getattr(c, "dataset_ids", []))}
        found.append(Entry(f"cube_{kind}", np.asarray(c.data_all if many else c.data, dtype=float), attrs, ()))
    return found


# the errors a reader raises on a file it cannot read (a truncated or malformed file), and a reader's
# optional package that is not installed (the structure reader's ASE): that class is not stored, with
# the reason; anything else is a bug and propagates
READ_ERRORS = (ValueError, OSError, IndexError, KeyError, ImportError)
# a missing package is said once per process, not for every output of a folder
_SAID: set = set()


def collect(output_file, classes: Iterable[str] = CLASSES, content: Optional[str] = None,
            say=print) -> List[Entry]:
    """The arrays of a run's files, by the GUI's readers, for the enabled ``classes``."""
    out = Path(output_file)
    classes = tuple(classes)
    if not classes:
        return []
    if content is None:
        content = out.read_text(errors="ignore")
    found: List[Entry] = []
    steps = [("band", {"band"}, lambda: _collect_dat(out, content, "band")),
             ("DOS", {"dos"}, lambda: _collect_dat(out, content, "dos")),
             ("fort.25", {"f25", "phonon"}, lambda: _collect_f25(out, content, classes)),
             ("COOP/COHP", {"coop"}, lambda: _collect_coop(out, content)),
             ("2D map", {"map"}, lambda: _collect_map(out, content)),
             ("structure factor", {"xfac"}, lambda: _collect_xfac(out, content)),
             ("geometry", {"geometry"}, lambda: _collect_geometry(out)),
             ("optimization and SCF history", {"opt_history", "scf"}, lambda: _collect_convergence(out, classes)),
             ("transport", {"transport"}, lambda: _collect_transport(out, say)),
             ("normal modes", {"modes"}, lambda: _collect_modes(out)),
             ("spectra", {"spectra"}, lambda: _collect_spectra(out)),
             ("cube", {"cube"}, lambda: _collect_cubes(out))]
    for what, need, run in steps:
        if not need & set(classes):
            continue
        try:
            found += run()
        except ImportError as e:
            if (what, str(e)) not in _SAID:
                _SAID.add((what, str(e)))
                say(f"⚠️  no {what} arrays in the database: {e} (the reader needs it)")
        except READ_ERRORS as e:
            say(f"⚠️  {out.name}: the {what} arrays were not stored ({type(e).__name__}: {e})")
    return found


def write_run(conn, material_id: str, calc_id: Optional[str], output_file, classes: Iterable[str] = CLASSES,
              content: Optional[str] = None, say=print) -> Dict[str, int]:
    """Store the run's arrays (collect) in property_arrays; returns the count per class. A class
    that finds no file this time keeps its stored rows (the files may be gone: the database is the
    record)."""
    counts: Dict[str, int] = {}
    if not has_table(conn):
        return counts
    for e in collect(output_file, classes, content, say):
        store(conn, material_id, calc_id, e.name, e.values, e.attrs, e.ops)
        cls = array_class(e.name)
        counts[cls] = counts.get(cls, 0) + 1
    return counts


# ------------------------------------------------------------------ reading a run whose files are gone
def find_db(path) -> Optional[Path]:
    """The nearest materials.db beside or above ``path``."""
    d = Path(os.path.abspath(path)).parent
    while True:
        db = d / "materials.db"
        if db.is_file():
            return db
        if d.parent == d:
            return None
        d = d.parent


_GROUP = {"band": (("band", ""), ("f25_band", "f25"), ("phonon_band", "f25")),
          "dos": (("dos", ""), ("f25_dos", "f25"), ("phonon_dos", "f25"))}


def _run_stem(path: Path, kind: str) -> str:
    from mace.gui import results
    from mace.plotting import f25 as F
    if F.is_f25_name(path.name):
        return results._stem(path.name, ())
    return results._stem(path.name, results.BAND_SUFFIXES if kind == "band" else results.DOS_SUFFIXES)


def reader_data(path, kind: str, db=None) -> Optional[Dict[str, Any]]:
    """band_raw's or dos_raw's data (f25_raw's for a fort.25) of the file ``path`` from materials.db
    (``db``, else the nearest beside or above it); None when the database has none for this file."""
    from mace.plotting import f25 as F
    from mace.utils import db_build
    path = Path(path)
    dbp = Path(db) if db else find_db(path)
    if dbp is None:
        return None
    conn = db_build.open_ro(dbp)
    if conn is None:
        return None
    try:
        if not has_table(conn):
            return None
        calc_id = _calc_for(conn, path.parent / f"{_run_stem(path, kind)}.out", dbp.parent)
        if calc_id is None:
            return None
        is_f25 = F.is_f25_name(path.name)
        for prefix, tag in _GROUP[kind]:
            if bool(tag) != is_f25:
                continue
            main = load(conn, calc_id, f"{prefix}_{'energies' if kind == 'band' else 'values'}")
            if main is None or main.attrs.get("file") != path.name:
                continue
            a = main.attrs
            if kind == "band":
                k, e = load(conn, calc_id, f"{prefix}_k").values, main.values
                beta = e.shape[1] > 1
                raw = {"name": path.name, "E": k[:, 0], "B": e[:, 0],
                       "Eb": k[:, 1] if beta else np.zeros(len(k)), "Bb": e[:, 1] if beta else np.zeros(e[:, 0].shape),
                       "ticks": load(conn, calc_id, f"{prefix}_ticks").values, "maxV": a["maxV"],
                       "labels": list(a["labels"]), "domain": a["domain"], "vacuum": a["vacuum"],
                       "has_potc": a["has_potc"], "homo": a["homo"], "fermi_note": a["fermi_note"],
                       "occupied_bands": None if a["domain"] == "phonon" else _occupied_bands(conn, calc_id)}
            else:
                energy = load(conn, calc_id, f"{prefix}_energy").values
                raw = {"name": path.name, "nspin": a["nspin"], "labels": list(a["labels"]), "maxV": a["maxV"],
                       "cols": [energy] + list(main.values.T), "domain": a["domain"], "vacuum": a["vacuum"],
                       "has_potc": a["has_potc"], "homo": a["homo"], "reach_note": a["reach_note"]}
            if tag:
                raw.update(f25_note=a.get("f25_note", ""), n_runs=a.get("n_runs", 1))
            return raw
        return None
    finally:
        conn.close()


def _occupied_bands(conn, calc_id: str) -> Optional[int]:
    """The occupied bands among the bands of a BAND run's file, half its electrons (the extractor's ``band_structure``
    row, less the bands below the file's first): for a run whose output is not here. None without the row."""
    props = _text_props(conn, calc_id, ("band_structure", "band_start"))
    try:
        n = json.loads(props["band_structure"])["occupied_bands"]
        return int(n) - (int(float(props.get("band_start") or 1)) - 1)
    except (KeyError, TypeError, ValueError):
        return None


def stored_partner(path, kind: str = "band", db=None) -> Optional[Path]:
    """The other half of a band + DOS figure (``kind``: the half ``path`` is) that materials.db stored
    for the same material, when its file is gone too: the DOS (or band) file of the material's run,
    a run with the same parent calculation first (the lineage rule, ``lineage_partners``), then the
    one nearest ``path``; None without one."""
    from mace.utils import db_build
    path = Path(path)
    dbp = Path(db) if db else find_db(path)
    conn = db_build.open_ro(dbp) if dbp is not None else None
    if conn is None:
        return None
    try:
        if not has_table(conn):
            return None
        calc_id = _calc_for(conn, path.parent / f"{_run_stem(path, kind)}.out", dbp.parent)
        row = conn.execute("SELECT material_id FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone() \
            if calc_id else None
        if row is None:
            return None
        mine = _parent(conn, calc_id)
        # the other half of the same domain: a phonon dispersion's phonon DOS, an electronic one's DOS
        phonon = load(conn, calc_id, f"phonon_{kind}_{'energies' if kind == 'band' else 'values'}") is not None
        other_kind = "dos" if kind == "band" else "band"
        tail = "values" if other_kind == "dos" else "energies"
        want = [f"phonon_{other_kind}_{tail}"] if phonon else [f"{other_kind}_{tail}", f"f25_{other_kind}_{tail}"]
        found = []
        for cid, out, blob in conn.execute(
                "SELECT c.calc_id, c.output_file, a.data FROM property_arrays a JOIN calculations c "
                f"ON c.calc_id = a.calc_id WHERE a.material_id = ? AND a.property_name IN ({','.join('?' * len(want))}) "
                "AND c.calc_id != ?", (row[0], *want, calc_id)):
            name = (header(blob).get("attrs") or {}).get("file")
            if out and name:
                other = Path(out) if Path(out).is_absolute() else dbp.parent / out
                found.append((mine is not None and _parent(conn, cid) == mine, other.parent / name))
        if not found:
            return None
        here = os.path.abspath(path).split(os.sep)
        return max(found, key=lambda f: (f[0], len(os.path.commonprefix([here, os.path.abspath(f[1]).split(os.sep)]))))[1]
    finally:
        conn.close()


def _parent(conn, calc_id: str) -> Optional[str]:
    """A calculation's parent: ``prerequisite_calc_id``, else ``geometry_source_calc_id`` (recorded or inferred)."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
    cols = [c for c in ("prerequisite_calc_id", "geometry_source_calc_id") if c in have]
    if not cols:
        return None
    r = conn.execute(f"SELECT {', '.join(cols)} FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
    return next((x for x in (r or ()) if x), None)


#: the calculation a half of a band + DOS figure comes from, and the other half's: (calc_type, calc_subtype)
_HALVES = {("band", "electronic"): ("BAND", None), ("dos", "electronic"): ("DOSS", None),
           ("band", "phonon"): ("FREQ", "PHONON_BAND"), ("dos", "phonon"): ("FREQ", "PHONON_DOS")}
#: the stored arrays naming the file of each half (attrs["file"])
_HALF_ARRAYS = {"band": ("band_energies", "f25_band_energies", "phonon_band_energies"),
                "dos": ("dos_values", "f25_dos_values", "phonon_dos_values")}


def lineage_partners(path, kind: str, domain: str, db=None) -> List[Path]:
    """The pairing rule through the database's lineage (round 59; after the folder rules): the other half of
    ``path``'s run (``kind`` "band": its DOS, else its band file) is the file of a calculation that shares the run's
    parent (``prerequisite_calc_id``, else ``geometry_source_calc_id``, recorded or inferred), wherever its folder
    is: a BAND with a DOSS (``domain`` "electronic"), a phonon dispersion with a phonon DOS ("phonon"). The file is
    the one its stored arrays name, else ``<stem>.DOSS.DAT``/``<stem>.BAND.DAT``/``<stem>.f25`` beside the output;
    only files that exist and may be opened. ``db``: the database (None: the nearest beside or above ``path``;
    "none": no rule)."""
    from mace.utils import db_build
    from mace.utils.recorded_files import may_open
    path = Path(path)
    if isinstance(db, str) and db.lower() == "none":
        return []
    dbp = Path(db) if db else find_db(path)
    conn = db_build.open_ro(dbp) if dbp is not None else None
    if conn is None:
        return []
    try:
        calc_id = _calc_for(conn, path.parent / f"{_run_stem(path, kind)}.out", dbp.parent)
        parent = _parent(conn, calc_id) if calc_id else None
        if parent is None:
            return []
        other = "dos" if kind == "band" else "band"
        want_type, want_sub = _HALVES[(other, domain)]
        have = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
        link = " OR ".join(f"{c} = ?" for c in ("prerequisite_calc_id", "geometry_source_calc_id") if c in have)
        n = link.count("?")
        out: List[Path] = []
        for cid, out_file, ctype, sub in conn.execute(
                f"SELECT calc_id, output_file, calc_type, calc_subtype FROM calculations WHERE calc_id != ? "
                f"AND ({link})", (calc_id, *([parent] * n))):
            if ctype != want_type or (sub or None) != want_sub or not out_file:
                continue
            o = Path(out_file) if Path(out_file).is_absolute() else dbp.parent / out_file
            names = []
            if has_table(conn):
                for name in _HALF_ARRAYS[other]:
                    got = load(conn, cid, name)
                    if got is not None and got.attrs.get("file"):
                        names.append(got.attrs["file"])
            names += [f"{o.stem}.{'DOSS' if other == 'dos' else 'BAND'}.DAT", f"{o.stem}.f25"]
            for name in dict.fromkeys(names):
                c = o.parent / name
                if c.is_file() and may_open(c) and c not in out:
                    out.append(c)
                    break
        return out
    finally:
        conn.close()


_SPECTRUM_TAILS = {"spectra_ir": ("_IRSPEC.DAT", ".IRSPEC.DAT"), "spectra_raman": ("_RAMSPEC.DAT", ".RAMSPEC.DAT")}


def stored_spectrum(path, db=None) -> Optional[np.ndarray]:
    """The IRSPEC.DAT or RAMSPEC.DAT columns materials.db stored for the file ``path`` (read_spectrum's
    array), when the file is gone; None when it holds none (``db`` "none": never)."""
    from mace.utils import db_build
    path = Path(path)
    name = next((n for n, tails in _SPECTRUM_TAILS.items() if path.name.upper().endswith(tuple(t.upper() for t in tails))),
                None)
    if name is None or (isinstance(db, str) and db.lower() == "none"):
        return None
    tail = next(t for t in _SPECTRUM_TAILS[name] if path.name.upper().endswith(t.upper()))
    dbp = Path(db) if db else find_db(path)
    conn = db_build.open_ro(dbp) if dbp is not None else None
    if conn is None:
        return None
    try:
        if not has_table(conn):
            return None
        calc_id = _calc_for(conn, path.parent / f"{path.name[:-len(tail)]}.out", dbp.parent)
        got = load(conn, calc_id, name) if calc_id else None
        return got.values if got is not None and got.attrs.get("file") == path.name else None
    finally:
        conn.close()


def _run_conn(out: Path, db):
    """(an open read-only connection, calc_id) of the run whose output is ``out`` in materials.db (``db``, else
    the nearest beside or above ``out``; "none": no database); (None, None) without one. The caller closes it."""
    from mace.utils import db_build
    if isinstance(db, str) and db.lower() == "none":
        return None, None
    dbp = Path(db) if db else find_db(out)
    conn = db_build.open_ro(dbp) if dbp is not None else None
    if conn is None:
        return None, None
    calc_id = _calc_for(conn, out, dbp.parent) if has_table(conn) else None
    if calc_id is None:
        conn.close()
        return None, None
    return conn, calc_id


def _text_props(conn, calc_id: str, names: Sequence[str]) -> Dict[str, Any]:
    return {n: (t if t is not None else v) for n, v, t in conn.execute(
        f"SELECT property_name, property_value, property_value_text FROM properties WHERE calc_id = ? "
        f"AND property_name IN ({','.join('?' * len(names))})", (calc_id, *names))}


def stored_transport(path, db=None) -> Optional[Dict[str, Any]]:
    """The BOLTZTRA files of the run ``path`` (one of its .dat files) belongs to, as materials.db stored them at
    extraction, for when the files are gone: {"files": {kind: file name}, "tensors": {kind: read_tensor's dict},
    "tdf": read_tdf's dict or None, "mesh_note"} (mace.utils.transport_plot's readers give the same dicts from the
    files; the TDF's alpha and beta blocks are two when the run is spin-polarized, its ``spin_polarized`` row; the
    mesh note is the run's ``transport_mesh_note``). None when it stores none of ``path`` (``db`` "none": never)."""
    from mace.utils import transport_plot as TP
    path = Path(path)
    m = TP.NAME_RE.match(path.name)
    if m is None:
        return None
    conn, calc_id = _run_conn(path.parent / f"{m.group('stem')}.out", db)
    if conn is None:
        return None
    try:
        files, tensors, tdf = {}, {}, None
        for kind in TP.FILE_KINDS:
            got = load(conn, calc_id, f"transport_{kind.lower()}")
            if got is None or not got.attrs.get("file"):
                continue
            a, v = got.attrs, got.values
            axes = tuple(a["axes"])
            files[kind] = a["file"]
            if kind == "TDF":
                tdf = {"axes": axes, "energy": v[:, 0].tolist(),
                       "diag": {x: v[:, 1 + i].tolist() for i, x in enumerate(axes)}}
                continue
            blocks: Dict[float, Dict[str, Any]] = {}
            for row in v.tolist():
                b = blocks.setdefault(row[0], {"T": row[0], "mu": [], "n": [], "diag": {x: [] for x in axes}})
                b["mu"].append(row[1])
                b["n"].append(row[2])
                for i, x in enumerate(axes):
                    b["diag"][x].append(row[3 + i])
            tensors[kind] = {"axes": axes, "unit": a.get("unit"), "blocks": [blocks[T] for T in sorted(blocks)],
                             "volumes": {float(k): x for k, x in (a.get("volumes") or {}).items()}}
        if path.name not in files.values():
            return None
        props = _text_props(conn, calc_id, ("spin_polarized", "transport_mesh_note"))
        if tdf is not None:
            tdf["spin_blocks"] = 2 if str(props.get("spin_polarized")) in ("True", "1", "1.0") else 1
        return {"files": files, "tensors": tensors, "tdf": tdf, "mesh_note": props.get("transport_mesh_note")}
    finally:
        conn.close()


def stored_modes(path, db=None) -> Optional[Dict[str, Any]]:
    """The normal modes materials.db stored for the FREQ output ``path``, for when it is gone: {"modes": [{mode,
    freq, irrep, imaginary, degeneracy, ir_active, ir_intens, raman_active, raman_intens}] (Crystal23FreqParser's
    rows), "displacements": {mode: (atoms, 3) array as printed, bohr}, "atoms"}; None when it stores none."""
    path = Path(path)
    conn, calc_id = _run_conn(path, db)
    if conn is None:
        return None
    try:
        table = load(conn, calc_id, "modes_table")
        if table is None or table.attrs.get("file") != path.name:
            return None
        disp = load(conn, calc_id, "modes_displacements")
    finally:
        conn.close()
    cols = list(table.attrs["columns"])
    irreps = list(table.attrs.get("irreps") or [])
    kinds = {"mode": int, "degeneracy": int, "imaginary": bool, "ir_active": bool, "raman_active": bool}
    modes = []
    for i, row in enumerate(table.values.tolist()):
        m = {c: (None if x != x else kinds.get(c, float)(x)) for c, x in zip(cols, row)}
        m["irrep"] = irreps[i] if i < len(irreps) else None
        modes.append(m)
    ids = (disp.attrs.get("modes") or []) if disp is not None else []
    return {"modes": modes, "displacements": {int(k): disp.values[i] for i, k in enumerate(ids)},
            "atoms": [tuple(a) for a in table.attrs.get("atoms") or []]}


# ------------------------------------------------------------------ cubes whose files are gone
_CUBE_TAIL = re.compile(r"_(DENS|POT|SPIN)\.CUBE$", re.IGNORECASE)


def stored_cube(path, db=None) -> Optional[Stored]:
    """The cube file ``path`` (a run's <stem>_DENS/_POT/_SPIN.CUBE) as materials.db stored it at extraction (``db``,
    else the nearest beside or above it; "none": never): the grid as printed and its header in the attributes;
    None when it holds none of this file."""
    path = Path(path)
    m = _CUBE_TAIL.search(path.name)
    if m is None:
        return None
    kind = next(k for token, k, _ in CUBE_TYPES if token == m.group(1).upper())
    conn, calc_id = _run_conn(path.parent / f"{path.name[:m.start()]}.out", db)
    if conn is None:
        return None
    try:
        got = load(conn, calc_id, f"cube_{kind}")
    finally:
        conn.close()
    return got if got is not None and got.attrs.get("file") == path.name else None


def _fill_cube(c, got: Stored) -> None:
    """CubeFile.read_cube's attributes from a stored cube (the same values the file gives it)."""
    a = got.attrs
    c.comment1, c.comment2 = a["comment1"], a["comment2"]
    c._parse_cell_parameters()
    c.natoms = int(a["natoms"])
    c.origin = np.asarray(a["origin"], dtype=float)
    c.nvoxels = np.asarray(a["nvoxels"], dtype=int)
    c.voxel_vectors = np.asarray(a["voxel_vectors"], dtype=float)
    c.lattice_vectors = np.zeros((3, 3))
    for i in range(3):
        c.lattice_vectors[i] = c.voxel_vectors[i] * c.nvoxels[i]
    c.atomic_numbers = [int(z) for z in a["numbers"]]
    c.atomic_positions = [np.asarray(p, dtype=float) for p in a["positions"]]
    c.n_datasets = int(a.get("n_datasets", 1))
    c.dataset_ids = list(a.get("dataset_ids") or [])
    if c.n_datasets > 1:
        c.data_all = got.values
        c.data = got.values[..., 0]
    else:
        c.data_all = None
        c.data = got.values


_STORED_CUBE_CLASS = None


def stored_cubefile(path, db=None, skip_vacuum: bool = False):
    """The cube engine's CubeFile of the cube file ``path`` from materials.db (stored_cube) when the file is gone:
    the file's own reading after the read (its type rule, slab handling, vacuum crop), ``source`` "database"; None
    when the database holds none of it."""
    global _STORED_CUBE_CLASS
    got = stored_cube(path, db)
    if got is None:
        return None
    import contextlib
    import io
    if _STORED_CUBE_CLASS is None:
        base = _cube_engine().CubeFile

        class StoredCube(base):
            """A CubeFile read from materials.db instead of its file."""

            def __init__(self, filename, stored, **kw):
                self._stored = stored
                super().__init__(filename, **kw)

            def read_cube(self):
                _fill_cube(self, self._stored)
        _STORED_CUBE_CLASS = StoredCube
    with contextlib.redirect_stdout(io.StringIO()):
        c = _STORED_CUBE_CLASS(str(path), got, skip_vacuum_detection=skip_vacuum)
    c.source = "database"
    return c


def write_stored_cube(path, folder, db=None) -> Optional[Path]:
    """The stored cube of ``path`` (stored_cube) written as a cube file under ``folder`` at ``path``'s own absolute
    path (so a reader that reads the path, the cube engine's type rule, reads the same words): every value as the
    float64 the file's reading gave (repr), which reads back bit for bit; None when nothing is stored."""
    got = stored_cube(path, db)
    if got is None:
        return None
    a = got.attrs
    dest = Path(folder).joinpath(*Path(os.path.abspath(path)).parts[1:])
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = int(a["natoms"])
    with open(dest, "w") as fh:
        fh.write(f"{a['comment1']}\n{a['comment2']}\n")
        fh.write(f"{n:5d} " + " ".join(repr(float(x)) for x in a["origin"]) + "\n")
        for k in range(3):
            fh.write(f"{int(a['nvoxels'][k]):5d} " + " ".join(repr(float(x)) for x in a["voxel_vectors"][k]) + "\n")
        for z, p in zip(a["numbers"], a["positions"]):
            fh.write(f"{int(z):5d} {float(z)!r} " + " ".join(repr(float(x)) for x in p) + "\n")
        if n < 0:
            fh.write(" ".join(str(x) for x in [int(a.get("n_datasets", 1))] + list(a.get("dataset_ids") or [])) + "\n")
        flat = got.values.ravel().tolist()
        for i in range(0, len(flat), 6):
            fh.write(" ".join(map(repr, flat[i:i + 6])) + "\n")
    return dest


# ------------------------------------------------------------------ trajectories (frame blocks)
def frames_per_block(n_atoms: int) -> int:
    """The frames of one block: TRAJ_BLOCK_BYTES of float64 positions, at least one frame."""
    return max(1, TRAJ_BLOCK_BYTES // (24 * max(1, int(n_atoms))))


def _block_name(name: str, k: int) -> str:
    return name if k == 0 else f"{name}.{k}"


def _delete_frames(conn, material_id: str, calc_id: Optional[str]) -> None:
    conn.execute("DELETE FROM property_arrays WHERE material_id = ? AND ifnull(calc_id, '') = ifnull(?, '') "
                 "AND property_name LIKE 'traj\\_%' ESCAPE '\\'", (material_id, calc_id))


def store_frames(db, material_id: str, calc_id: Optional[str], blocks: Iterable[Dict[str, Any]], numbers,
                 attrs: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """Store every frame of a trajectory on calculation ``calc_id`` of ``db`` (a MaterialDatabase): ``blocks``
    yields each frame block's arrays (TRAJ_ARRAYS names, frames first; traj_positions in every block), ``numbers``
    the atomic numbers (or block 0's "traj_numbers"; its "_attrs" join ``attrs``). Each block is encoded before a transaction is opened, then written in a short transaction
    of its own (LZMA's CPU time is never spent holding the write lock); the first one deletes every traj_ row the
    calculation had, so a shorter re-store leaves no stale block. Block 0 and traj_numbers go last: traj_numbers'
    attributes hold the frame count, the block count and each block's frames (``attrs`` beside them), and a reader
    reads only the blocks they name. No limit: every frame is stored. Returns {"frames", "blocks"}; nothing is
    written (the stored rows are kept) when ``blocks`` yields none."""
    sizes: List[int] = []
    first: Optional[Dict[str, Any]] = None
    cleared = False
    for block in blocks:
        size = len(block["traj_positions"])
        if size == 0:
            continue
        k = len(sizes)
        sizes.append(size)
        if k == 0:
            first = block
            continue
        rows = [_encoded(_block_name(name, k), block[name]) for name in TRAJ_ARRAYS if block.get(name) is not None]
        with db.transaction() as conn:
            if not cleared:
                _delete_frames(conn, material_id, calc_id)
                cleared = True
            for row in rows:
                _insert(conn, material_id, calc_id, row)
    if first is None:
        return {"frames": 0, "blocks": 0}
    numbers = first.get("traj_numbers", numbers)
    head = {**(attrs or {}), **(first.get("_attrs") or {}), "frames": int(sum(sizes)), "blocks": len(sizes),
            "block_frames": sizes}
    rows = [_encoded(name, first[name]) for name in TRAJ_ARRAYS if first.get(name) is not None]
    rows.append(_encoded("traj_numbers", np.asarray(numbers, dtype=np.int64), head))
    with db.transaction() as conn:
        if not cleared:
            _delete_frames(conn, material_id, calc_id)
        for row in rows:
            _insert(conn, material_id, calc_id, row)
    return {"frames": head["frames"], "blocks": head["blocks"]}


def _traj_conn(path, db, calc_id: Optional[str]):
    """(read-only connection, calc_id) of the run whose output is ``path`` (or of ``calc_id`` in ``db``)."""
    if calc_id is None:
        return _run_conn(Path(path), db)
    from mace.utils import db_build
    if db is None or (isinstance(db, str) and db.lower() == "none"):
        return None, None
    conn = db_build.open_ro(Path(db))
    if conn is None:
        return None, None
    if not has_table(conn):
        conn.close()
        return None, None
    return conn, calc_id


def stored_trajectory(path=None, db=None, calc_id: Optional[str] = None, file: Optional[str] = None
                      ) -> Optional[Stored]:
    """The stored trajectory's head of the run whose output is ``path`` (or of calculation ``calc_id`` of ``db``):
    traj_numbers (the atomic numbers) with the frame count, block count, each block's frames and what the store
    recorded beside them in ``attrs``; None when no trajectory is stored (``file``: none read from that file).
    Decodes no frame."""
    conn, cid = _traj_conn(path, db, calc_id)
    if conn is None:
        return None
    try:
        got = load(conn, cid, "traj_numbers")
    finally:
        conn.close()
    if got is None or not got.attrs.get("block_frames") or (file is not None and got.attrs.get("file") != file):
        return None
    return got


def _load_block(conn, calc_id: str, k: int) -> Dict[str, np.ndarray]:
    """The arrays of frame block ``k``."""
    out = {}
    for name in TRAJ_ARRAYS:
        got = load(conn, calc_id, _block_name(name, k))
        if got is not None:
            out[name] = got.values
    if "traj_positions" not in out:
        raise ValueError(f"frame block {k} of {calc_id} is not stored")
    return out


def stored_frames(path=None, db=None, start: Optional[int] = None, stop: Optional[int] = None, every: int = 1,
                  calc_id: Optional[str] = None):
    """The stored frames (stored_trajectory) from ``start`` to ``stop`` (all by default), every ``every``-th,
    lazily: one {"index", "positions", "cell", "energy", "time", "step"} per frame (None where not stored), in the
    file's order; only the blocks that hold a wanted frame are decoded."""
    conn, cid = _traj_conn(path, db, calc_id)
    if conn is None:
        return
    try:
        head = load(conn, cid, "traj_numbers")
        sizes = list((head.attrs.get("block_frames") or []) if head is not None else [])
        n = sum(sizes)
        lo_want = 0 if start is None else max(0, int(start))
        hi_want = n if stop is None else min(n, int(stop))
        every = max(1, int(every))
        lo = 0
        for k, size in enumerate(sizes):
            a, b = lo, min(lo + size, hi_want)
            lo += size
            i0 = lo_want if a <= lo_want else lo_want + -(-(a - lo_want) // every) * every
            if i0 >= b:
                continue
            block = _load_block(conn, cid, k)
            for i in range(i0, b, every):
                j = i - a
                yield {"index": i, "positions": block["traj_positions"][j],
                       **{key: (block[name][j] if name in block else None)
                          for key, name in (("cell", "traj_cells"), ("energy", "traj_energies"),
                                            ("time", "traj_times"), ("step", "traj_steps"))}}
    finally:
        conn.close()


# ------------------------------------------------------------------ another code's final geometry
def structure_entries(structure, attrs: Optional[Dict[str, Any]] = None) -> List[Entry]:
    """geometry_cell, geometry_cart and geometry_numbers of a code-neutral Structure (mace.core.structure: another
    code's final geometry), the cell rows a structure has none of as NaN; ``attrs`` (with its ``pbc``) on the cell."""
    nan = [float("nan")] * 3
    cell = [list(r) if r is not None else nan for r in structure.lattice]
    head = {**(attrs or {}), "pbc": [bool(r is not None) for r in structure.lattice]}
    return [Entry("geometry_cell", np.asarray(cell, dtype=float), head, ()),
            Entry("geometry_cart", np.asarray([list(p) for p in structure.positions], dtype=float), {}, ()),
            Entry("geometry_numbers", np.asarray(structure.numbers, dtype=np.int64), {}, ())]


def final_atoms(conn, calc_id: str):
    """(ase Atoms, attrs of geometry_cell) of the final structure stored for ``calc_id``, or None when none is: the one
    reader of the three geometry arrays. A slab, polymer or molecule stored without vectors along its open directions
    (NaN rows, ``structure_entries``) gets the vacuum box its output opens with (``structures.code_payload``)."""
    got = [load(conn, calc_id, name) for name in ("geometry_cell", "geometry_cart", "geometry_numbers")]
    if any(g is None for g in got):
        return None
    cell, cart, numbers = (g.values for g in got)
    attrs = got[0].attrs
    pbc = [bool(x) for x in attrs.get("pbc") or [True, True, True]]
    if np.isfinite(cell).all():
        from ase import Atoms
        return Atoms(numbers=[int(z) for z in numbers], positions=cart, cell=cell, pbc=pbc), attrs
    from mace.core.structure import Structure
    from mace.gui.structures import SAVE_VACUUM
    s = Structure(tuple(int(z) for z in numbers), tuple(tuple(map(float, p)) for p in cart),
                  tuple(tuple(map(float, r)) if np.isfinite(r).all() else None for r in cell))
    return s.to_ase(vacuum=SAVE_VACUUM), attrs


def store_entries(conn, material_id: str, calc_id: Optional[str], entries: Iterable[Entry]) -> Dict[str, int]:
    """store() each entry; the count per class (write_run's)."""
    counts: Dict[str, int] = {}
    if not has_table(conn):
        return counts
    for e in entries:
        store(conn, material_id, calc_id, e.name, e.values, e.attrs, e.ops)
        cls = array_class(e.name)
        counts[cls] = counts.get(cls, 0) + 1
    return counts


# ------------------------------------------------------------------ headers without the data
def row_header(conn, array_id: int) -> Dict[str, Any]:
    """The JSON header of one property_arrays row (its precision, shape and attributes), read without its data:
    the BLOB's first bytes only."""
    head = conn.execute("SELECT substr(data, 1, 8) FROM property_arrays WHERE array_id = ?", (array_id,)).fetchone()
    if head is None or bytes(head[0][:4]) != MAGIC:
        raise ValueError("not a MACE array (no MDA1 header)")
    n = int.from_bytes(bytes(head[0][4:8]), "little")
    text = conn.execute("SELECT substr(data, 9, ?) FROM property_arrays WHERE array_id = ?", (n, array_id)).fetchone()
    return json.loads(bytes(text[0]))


def stored_cube_db(path, db=None) -> Optional[Path]:
    """The materials.db (``db``, else the nearest beside or above ``path``) that holds the cube file ``path``, found
    from the row's header only (nothing decoded); None when none holds it."""
    from mace.utils import db_build
    path = Path(path)
    m = _CUBE_TAIL.search(path.name)
    if m is None or (isinstance(db, str) and db.lower() == "none"):
        return None
    kind = next(k for token, k, _ in CUBE_TYPES if token == m.group(1).upper())
    dbp = Path(db) if db else find_db(path)
    conn, calc_id = _run_conn(path.parent / f"{path.name[:m.start()]}.out", db)
    if conn is None:
        return None
    try:
        row = conn.execute("SELECT array_id FROM property_arrays WHERE calc_id = ? AND property_name = ? "
                           "ORDER BY array_id DESC LIMIT 1", (calc_id, f"cube_{kind}")).fetchone()
        ok = row is not None and (row_header(conn, row[0]).get("attrs") or {}).get("file") == path.name
    finally:
        conn.close()
    return dbp if ok else None
