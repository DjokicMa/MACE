#!/usr/bin/env python3
"""Storage benchmark for full arrays in materials.db (1.1.7 DBA-0, gate DBA). Development tool, not
shipped, not collected by pytest.

Standard library + numpy only. h5py, zstandard, lz4, blosc2 and Python 3.14's compression.zstd are
imported lazily and measured for information only ("not installed" when missing); decoding a
combination the tool calls "required_only" never needs them. One process, no workers.

    python tests/tools/bench_db_arrays.py --selftest [--out DIR]
    python tests/tools/bench_db_arrays.py --inputs suite|fixtures --out DIR [--repeat 5]
    python tests/tools/bench_db_arrays.py --inputs corpus --corpus DIR --out DIR [--repeat 5]
    python tests/tools/bench_db_arrays.py --inputs suite --build-db --out DIR [--combo F/FILTER/CODEC/PREC]
    python tests/tools/bench_db_arrays.py --f5-probe --out DIR [--v116 DIR]
    python tests/tools/bench_db_arrays.py --merge DIR [DIR ...] --out DIR

Shards (each process under a dev node's CPU limit): --class A,cube (classes A-D or kinds),
--files REGEX (searched in the file's relative name) and --shard K/N (every N-th selected file from
the K-th) narrow the files; --combo narrows the matrix; --merge sums the shards' bench.json (or
bench.json.xz) into one summary.tsv.

The matrix (per array): format {raw, npy, npz, hdf5*} x filter {none, shuffle, delta, delta+shuffle}
x codec {none, zlib-1/6/9, lzma-1/6/9/9e, bz2-9; zstd-3/19*, lz4*, blosc2*} x precision {float64,
float32, qabs (integers of the smallest printed step), qdec (decimal mantissa + exponent of the
printed digits)}; * = informational. The lossless test is the printed round trip: decode, print every
value back in the token's own format (Fortran 0.ddddE+xx, d.dddE+xx or fixed) and compare with the
file's token byte for byte.

Output in --out: bench.json (one record per array x combination; sorted keys, no timestamps),
summary.tsv (one row per class x combination), env.json (Python, numpy, SQLite, CPU, cores, load
average before/after, the repository's HEAD). --out refuses the repository, the corpus and RAM
file systems (/tmp, /dev/shm, tmpfs) unless --allow-ram is given (indicative numbers only).
"""
import argparse
import bz2
import io
import json
import lzma
import math
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

TOOL_VERSION = 1
MAGIC = b"MDA1"
REPO_GUESS = next((p for p in Path(__file__).resolve().parents if (p / "mace_cli").is_file() and (p / "mace").is_dir()),
                  Path(__file__).resolve().parents[2])
NUMERIC_KINDS = "fiu"
PRECISIONS = ("float64", "float32", "qabs", "qdec")
FILTERS = ("none", "shuffle", "delta", "delta+shuffle")
REQUIRED_CODECS = ("none", "zlib-1", "zlib-6", "zlib-9", "lzma-1", "lzma-6", "lzma-9", "lzma-9e", "bz2-9")
INFO_CODECS = ("zstd-3", "zstd-19", "stdlib-zstd-3", "lz4", "blosc2")
CLASSES = {"band": "A", "dos": "A", "f25": "A", "phonbands": "A", "geometry": "B", "trajectory": "C",
           "trajectory-synthetic": "C",
           "cube": "D"}
TOKEN = re.compile(r"[-+]?\d*\.\d+(?:[Ee][-+]?\d+)?")
SUITE_PATTERNS = (("band", ("*.BAND.DAT", "*.BAND.DAT.xz", "BAND.DAT")),
                  ("dos", ("*.DOSS.DAT", "*.DOSS.DAT.xz", "DOSS.DAT")),
                  ("phonbands", ("*.PHONBANDS.DAT", "*.PHONBANDS.DAT.xz", "PHONBANDS.DAT")),
                  ("f25", ("*.f25", "*.f25.xz", "*.fort.25", "fort.25", "fort.25.xz")),
                  ("cube", ("*.CUBE", "*.CUBE.xz", "*.cube", "*.cube.xz", "*_CUBE.DAT", "*_CUBE.DAT.xz")),
                  ("geometry", ("*opt*.out", "*opt*.out.xz", "*OPT*.out", "*OPT*.out.xz")))


# ---------------------------------------------------------------- codecs


def _opt_module(name):
    try:
        if name == "stdlib-zstd":
            from compression import zstd       # Python 3.14+ (PEP 784)
            return zstd
        return __import__(name)
    except Exception:
        return None


def codec_table():
    """{name: (compress, decompress, required)}; informational codecs only when installed."""
    t = {"none": (lambda b: b, lambda b: b, True)}
    for lv in (1, 6, 9):
        t[f"zlib-{lv}"] = (lambda b, lv=lv: zlib.compress(b, lv), zlib.decompress, True)
    for p, extreme in ((1, False), (6, False), (9, False), (9, True)):
        preset = p | (lzma.PRESET_EXTREME if extreme else 0)
        t[f"lzma-{p}{'e' if extreme else ''}"] = (lambda b, preset=preset: lzma.compress(b, preset=preset),
                                                  lzma.decompress, True)
    t["bz2-9"] = (lambda b: bz2.compress(b, 9), bz2.decompress, True)
    zs = _opt_module("zstandard")
    if zs is not None:
        for lv in (3, 19):
            t[f"zstd-{lv}"] = (lambda b, lv=lv: zs.ZstdCompressor(level=lv).compress(b),
                               lambda b: zs.ZstdDecompressor().decompress(b), False)
    sz = _opt_module("stdlib-zstd")
    if sz is not None:
        t["stdlib-zstd-3"] = (lambda b: sz.compress(b, level=3), sz.decompress, False)
    l4 = _opt_module("lz4")
    if l4 is not None:
        import lz4.frame
        t["lz4"] = (lz4.frame.compress, lz4.frame.decompress, False)
    bl = _opt_module("blosc2")
    if bl is not None:
        t["blosc2"] = (lambda b: bl.compress(b, clevel=5), bl.decompress, False)
    return t


def optional_status():
    out = {}
    for name in ("h5py", "zstandard", "lz4", "blosc2", "stdlib-zstd"):
        m = _opt_module(name)
        out[name] = getattr(m, "__version__", "installed") if m is not None else "not installed"
    for name in ("zlib", "lzma", "bz2", "_lzma", "_bz2"):
        try:
            __import__(name)
            out[name] = "ok"
        except ImportError:
            out[name] = "missing"
    return out


# ---------------------------------------------------------------- printed tokens and the round trip


class Tokens:
    """The numeric tokens of one array as printed in its file, and how to print a value back."""

    def __init__(self, tokens, shape):
        self.tokens = list(tokens)
        self.shape = tuple(shape)
        self.values = np.array([float(t) for t in self.tokens], dtype=np.float64).reshape(self.shape)
        self.specs = [self._spec(t) for t in self.tokens]

    @staticmethod
    def _spec(t):
        """(lead, frac_digits, exp_digits or 0, int_digits): lead 'E0' (0.ddd or .ddd mantissa),
        'E1' (d.ddd mantissa) or 'F' (no exponent)."""
        s = t.lstrip("+-")
        mant, _, exp = s.partition("E") if "E" in s else s.partition("e")
        ip, _, fp = mant.partition(".")
        if not exp:
            return ("F", len(fp), 0, len(ip))
        if ip.strip("0") == "" and fp.strip("0") != "":
            return ("E0", len(fp), len(exp.lstrip("+-")), len(ip))
        if ip.strip("0") == "" and fp.strip("0") == "":
            return ("Z", len(fp), len(exp.lstrip("+-")), len(ip))
        return ("E1", len(fp), len(exp.lstrip("+-")), len(ip))

    def style(self):
        kinds = {s[0] for s in self.specs if s[0] != "Z"}
        fracs = {s[1] for s in self.specs}
        return {"kinds": sorted(kinds), "frac_digits": sorted(fracs), "uniform": len(kinds) <= 1 and len(fracs) == 1}

    def nsig(self):
        """Significant digits of the E tokens (None for fixed-point arrays)."""
        n = 0
        for lead, frac, _, ip in self.specs:
            if lead == "F":
                return None
            n = max(n, frac if lead in ("E0", "Z") else frac + 1)
        return n or None

    def min_step_exp(self):
        """log10 of the smallest printed step (the last digit's unit) over nonzero tokens."""
        best = None
        for t, (lead, frac, _, _) in zip(self.tokens, self.specs):
            if lead == "Z":
                continue
            m = re.search(r"[Ee]([-+]?\d+)$", t)
            e = int(m.group(1)) if m else 0
            if lead == "E0":
                u = e - frac
            elif lead == "E1":
                u = e - frac
            else:
                u = -frac
            best = u if best is None else min(best, u)
        return best

    @staticmethod
    def _exp(e, width):
        return ("-" if e < 0 else "+") + str(abs(e)).rjust(max(width, 2), "0")

    def _fmt(self, v, spec, tok):
        lead, frac, ew, ip = spec
        neg = math.copysign(1.0, v) < 0
        sign = "-" if neg else ""
        if lead == "Z":
            # a printed zero: reproduced only by an exact zero of the same sign
            return tok.lstrip("+") if v == 0.0 and (neg == tok.startswith("-")) else repr(v)
        if lead == "F":
            s = "%.*f" % (frac, v)
            if ip == 0:
                s = s.replace("0.", ".", 1)
            return s
        if v == 0.0 or not math.isfinite(v):
            return repr(v)
        if lead == "E1":
            s = "%.*E" % (frac, abs(v))
            m, _, e = s.partition("E")
            return sign + m + "E" + self._exp(int(e), ew)
        s = "%.*E" % (frac - 1, abs(v))
        m, _, e = s.partition("E")
        digits = m.replace(".", "")
        return sign + ("0" if ip else "") + "." + digits + "E" + self._exp(int(e) + 1, ew)

    def roundtrip(self, decoded):
        """(ok, n_mismatch, first mismatch): every decoded value printed back in its token's format."""
        flat = np.asarray(decoded, dtype=np.float64).ravel().tolist()
        bad, first = 0, None
        for v, spec, tok in zip(flat, self.specs, self.tokens):
            if self._fmt(v, spec, tok) != tok.lstrip("+"):
                bad += 1
                if first is None:
                    first = [tok, self._fmt(v, spec, tok)]
        return bad == 0 and len(flat) == len(self.tokens), bad, first


# ---------------------------------------------------------------- precision, filter, serialization


def to_streams(tok, precision):
    """[(name, ndarray)], params; None when the precision cannot hold the array (reason in params)."""
    v = tok.values
    if precision == "float64":
        return [("v", v.astype("<f8"))], {}
    if precision == "float32":
        return [("v", v.astype("<f4"))], {}
    if precision == "qabs":
        u = tok.min_step_exp()
        if u is None:
            u = 0
        k = -u
        scaled = v * (10.0 ** k) if k >= 0 else v / (10.0 ** -k)
        if not np.all(np.isfinite(scaled)) or np.max(np.abs(scaled), initial=0.0) >= 2.0 ** 53:
            return None, {"reason": f"step 1e{u} needs more than 53 bits"}
        ints = np.rint(scaled).astype(np.int64)
        big = np.max(np.abs(ints), initial=0)
        dt = "<i1" if big < 2 ** 7 else "<i2" if big < 2 ** 15 else "<i4" if big < 2 ** 31 else "<i8"
        streams = [("q", ints.astype(dt))]
        negzero = np.flatnonzero((v == 0) & np.signbit(v))
        if negzero.size:                              # printed negative zeros, by flat index
            streams.append(("nz", negzero.astype("<i8")))
        return streams, {"step_exp": int(u)}
    if precision == "qdec":
        n = tok.nsig()
        if n is None:                                 # fixed-point tokens: one exponent, the step's
            streams, params = to_streams(tok, "qabs")
            return streams, (dict(params, fixed=True) if streams is not None else params)
        a = np.abs(v)
        nz = a > 0
        e = np.zeros(v.shape, dtype=np.int64)
        e[nz] = np.floor(np.log10(a[nz])).astype(np.int64)
        p = (n - 1 - e).astype(np.float64)
        m = np.where(p >= 0, v * np.power(10.0, np.abs(p)), v / np.power(10.0, np.abs(p)))
        m = np.rint(m)
        hi = np.abs(m) >= 10.0 ** n
        m[hi] = np.rint(m[hi] / 10.0)
        e[hi] += 1
        lo = nz & (np.abs(m) < 10.0 ** (n - 1))
        m[lo] = np.rint(m[lo] * 10.0)
        e[lo] -= 1
        e[~nz & (np.signbit(v))] = -128               # a printed negative zero
        if e[nz].size and (e[nz].min() < -127 or e[nz].max() > 127):
            return None, {"reason": "decimal exponent outside int8"}
        mdt = "<i4" if n <= 9 else "<i8"
        return [("m", m.astype(mdt)), ("e", e.astype("<i1"))], {"nsig": int(n)}
    raise ValueError(precision)


def from_streams(streams, precision, params, shape):
    if precision in ("float64", "float32"):
        return streams["v"].astype(np.float64).reshape(shape)
    if precision == "qabs" or (precision == "qdec" and params.get("fixed")):
        k = -params["step_exp"]
        q = streams["q"].astype(np.float64)
        out = (q / (10.0 ** k) if k >= 0 else q * (10.0 ** -k)).ravel()
        if "nz" in streams:
            out[streams["nz"].astype(np.int64).ravel()] = -0.0
        return out.reshape(shape)
    if precision == "qdec":
        n = params["nsig"]
        m = streams["m"].astype(np.float64)
        e = streams["e"].astype(np.int64)
        negzero = e == -128
        e = np.where(negzero, 0, e)
        p = (n - 1 - e).astype(np.float64)
        out = np.where(p >= 0, m / np.power(10.0, np.abs(p)), m * np.power(10.0, np.abs(p)))
        out[negzero] = -0.0
        return out.reshape(shape)
    raise ValueError(precision)


def _uint_view(a):
    return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize])


def delta_encode(a):
    u = _uint_view(np.ascontiguousarray(a)).copy()
    if u.ndim and u.shape[0] > 1:
        u[1:] = u[1:] - u[:-1]                        # wraps: exact on the bit patterns
    return u.view(a.dtype)


def delta_decode(a):
    u = _uint_view(np.ascontiguousarray(a))
    if u.ndim and u.shape[0] > 1:
        u = np.cumsum(u, axis=0, dtype=u.dtype)
    return u.view(a.dtype)


def shuffle(b, itemsize):
    if itemsize == 1:
        return b
    return np.frombuffer(b, np.uint8).reshape(-1, itemsize).T.tobytes()


def unshuffle(b, itemsize):
    if itemsize == 1:
        return b
    return np.frombuffer(b, np.uint8).reshape(itemsize, -1).T.tobytes()


def _check_dtype(dt):
    dt = np.dtype(dt)
    if dt.kind not in NUMERIC_KINDS or dt.hasobject:
        raise ValueError(f"refused dtype {dt}")
    return dt


def encode(tok, fmt, filt, codec, precision, codecs):
    streams, params = to_streams(tok, precision)
    if streams is None:
        return None, params
    if fmt == "npz":
        bio = io.BytesIO()
        meta = np.frombuffer(json.dumps({"p": precision, "q": params, "shape": list(tok.shape)}).encode(), np.uint8)
        np.savez_compressed(bio, meta=meta, **{n: a for n, a in streams})
        return bio.getvalue(), params
    if fmt == "hdf5":
        import h5py
        bio = io.BytesIO()
        with h5py.File(bio, "w") as f:
            f.attrs["meta"] = json.dumps({"p": precision, "q": params, "shape": list(tok.shape)})
            for n, a in streams:
                f.create_dataset(n, data=a, compression="gzip", compression_opts=6, shuffle=(filt == "shuffle"))
        return bio.getvalue(), params
    head = {"p": precision, "q": params, "f": filt, "c": codec, "fmt": fmt, "shape": list(tok.shape),
            "s": [[n, a.dtype.str, list(a.shape)] for n, a in streams]}
    parts = []
    for n, a in streams:
        if "delta" in filt:
            a = delta_encode(a)
        if fmt == "npy":
            bio = io.BytesIO()
            np.save(bio, a, allow_pickle=False)
            parts.append(bio.getvalue())
        else:
            b = a.tobytes()
            parts.append(shuffle(b, a.dtype.itemsize) if "shuffle" in filt else b)
    body = codecs[codec][0](b"".join(parts))
    h = json.dumps(head, separators=(",", ":"), sort_keys=True).encode()
    return MAGIC + len(h).to_bytes(4, "little") + h + body, params


def decode(blob, codecs, fmt_hint=None):
    """The float64 array of one BLOB (raw/npy: self-describing header; npz/hdf5: their own)."""
    if fmt_hint == "npz":
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            streams = {k: z[k] for k in z.files if k != "meta"}
        for a in streams.values():
            _check_dtype(a.dtype)
        return from_streams(streams, meta["p"], meta["q"], tuple(meta["shape"]))
    if fmt_hint == "hdf5":
        import h5py
        with h5py.File(io.BytesIO(blob), "r") as f:
            meta = json.loads(f.attrs["meta"])
            streams = {k: f[k][()] for k in f.keys()}
        return from_streams(streams, meta["p"], meta["q"], tuple(meta["shape"]))
    if blob[:4] != MAGIC:
        raise ValueError("not an array BLOB")
    hl = int.from_bytes(blob[4:8], "little")
    head = json.loads(blob[8:8 + hl])
    if head["c"] not in codecs:
        raise ValueError(f"codec {head['c']} not available")
    body = codecs[head["c"]][1](blob[8 + hl:])
    streams, pos = {}, 0
    if head["fmt"] == "npy":
        bio = io.BytesIO(body)
        for n, dt, shp in head["s"]:
            a = np.load(bio, allow_pickle=False)
            _check_dtype(a.dtype)
            streams[n] = delta_decode(a) if "delta" in head["f"] else a
    else:
        for n, dt, shp in head["s"]:
            dt = _check_dtype(dt)
            nb = dt.itemsize * int(np.prod(shp, dtype=np.int64))
            b = body[pos:pos + nb]
            pos += nb
            if "shuffle" in head["f"]:
                b = unshuffle(b, dt.itemsize)
            a = np.frombuffer(b, dt).reshape(shp)
            streams[n] = delta_decode(a) if "delta" in head["f"] else a
    return from_streams(streams, head["p"], head["q"], tuple(head["shape"]))


def combinations(codecs, have_h5py, only=None):
    out = []
    for prec in PRECISIONS:
        for filt in FILTERS:
            for c in codecs:
                if codecs[c][2] or filt in ("none", "shuffle"):
                    out.append(("raw", filt, c, prec))
        for c in codecs:
            if codecs[c][2]:
                out.append(("npy", "none", c, prec))
        out.append(("npz", "none", "zip-deflate", prec))
        if have_h5py:
            out.append(("hdf5", "none", "gzip-6", prec))
            out.append(("hdf5", "shuffle", "gzip-6", prec))
    if only:
        out = [c for c in out if "/".join(c) in only or any(re.fullmatch(p, "/".join(c)) for p in only)]
    return out


def required_only(combo, codecs):
    fmt, filt, codec, prec = combo
    if fmt == "hdf5":
        return False
    if fmt == "npz":
        return True
    return codecs[codec][2]


# ---------------------------------------------------------------- readers (bench-only; tokens kept)


def read_text(path):
    p = Path(path)
    if p.name.endswith(".xz"):
        return lzma.decompress(p.read_bytes()).decode("latin-1")
    return p.read_text(encoding="latin-1")


def _table_arrays(text):
    """BAND.DAT/DOSS.DAT/PHONBANDS.DAT: the data lines (not '#', '@', '&') as one (rows, cols) array."""
    rows = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s[0] in "#@&":
            continue
        rows.append(TOKEN.findall(ln))
    if not rows:
        return []
    width = max(len(r) for r in rows)
    if all(len(r) == width for r in rows):
        return [("table", [t for r in rows for t in r], (len(rows), width))]
    flat = [t for r in rows for t in r]
    return [("table", flat, (len(flat),))]


def _f25_arrays(text):
    lines = text.splitlines()
    out, i, n = [], 0, len(lines)
    while i < n:
        ln = lines[i]
        if not ln.startswith("-%-"):
            i += 1
            continue
        kind = ln[4:8].strip()
        try:
            nrow, ncol = int(ln[8:13]), int(ln[13:18])
        except ValueError:
            i += 1
            continue
        total, vals, j = nrow * ncol, [], i + 3
        while len(vals) < total and j < n and not lines[j].startswith("-%-"):
            vals.extend(TOKEN.findall(lines[j]))
            j += 1
        vals = vals[:total]
        if vals:
            shape = (ncol, nrow) if len(vals) == total else (len(vals),)
            out.append((f"{kind}{len(out)}", vals, shape))
        i = j
    return out


def _cube_arrays(text):
    lines = text.splitlines()
    t = lines[2].split()
    nat = int(t[0])
    shape = tuple(int(lines[3 + k].split()[0]) for k in range(3))
    start = 6 + abs(nat) + (1 if nat < 0 else 0)
    toks = []
    for ln in lines[start:]:
        toks.extend(TOKEN.findall(ln))
    total = int(np.prod(shape))
    toks = toks[:total]
    return [("grid", toks, shape if len(toks) == total else (len(toks),))]


_GEO_HEAD = re.compile(r"ATOMS IN THE ASYMMETRIC UNIT\s+\d+\s+-\s+ATOMS IN THE UNIT CELL:\s+(\d+)")


def _geometry_arrays(text):
    """CRYSTAL output: every 'ATOMS IN THE ASYMMETRIC UNIT' block (fractional/Cartesian x, y, z) and
    the lattice line above it. The last block is the final geometry (class B); all blocks of one
    size, in order, are the optimization history (class C)."""
    lines = text.splitlines()
    frames = []
    for i, ln in enumerate(lines):
        m = _GEO_HEAD.search(ln)
        if not m:
            continue
        nat = int(m.group(1))
        cell = []
        for k in range(i - 1, max(i - 6, 0), -1):
            toks = TOKEN.findall(lines[k])
            if len(toks) == 6 and "VOLUME" not in lines[k]:
                cell = toks
                break
        pos = []
        for row in lines[i + 3:i + 3 + nat]:
            toks = TOKEN.findall(row)
            if len(toks) >= 3:
                pos.extend(toks[-3:])
        if len(pos) == 3 * nat:
            frames.append((pos, cell, nat))
    if not frames:
        return [], []
    pos, cell, nat = frames[-1]
    final = [("positions", pos, (nat, 3))]
    if cell:
        final.append(("cell", cell, (6,)))
    hist = [f for f in frames if f[2] == nat]
    history = []
    if len(hist) > 1:
        history.append(("history", [t for f in hist for t in f[0]], (len(hist), nat, 3)))
    return final, history


def arrays_of(kind, path):
    """[(class kind, array name, tokens, shape)] of one file."""
    text = read_text(path)
    if kind in ("band", "dos", "phonbands"):
        return [(kind, n, t, s) for n, t, s in _table_arrays(text)]
    if kind == "f25":
        return [("f25", n, t, s) for n, t, s in _f25_arrays(text)]
    if kind == "cube":
        return [("cube", n, t, s) for n, t, s in _cube_arrays(text)]
    if kind == "geometry":
        final, history = _geometry_arrays(text)
        return [("geometry", n, t, s) for n, t, s in final] + [("trajectory", n, t, s) for n, t, s in history]
    raise ValueError(kind)


def synthetic_trajectory(natoms, frames, seed, decimals=6):
    """A LAMMPS-like dump: positions on a lattice with thermal noise and a slow drift, printed '%.6f'
    (synthetic data, not the corpus)."""
    rng = np.random.default_rng(seed)
    side = int(round(natoms ** (1 / 3))) + 1
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)[:natoms] * 3.6
    walk = np.cumsum(rng.normal(0, 0.02, (frames, natoms, 3)), axis=0)
    pos = grid[None] + rng.normal(0, 0.08, (frames, natoms, 3)) + walk
    toks = ["%.*f" % (decimals, x) for x in pos.ravel().tolist()]
    return [("trajectory-synthetic", "positions", toks, (frames, natoms, 3))]


# ---------------------------------------------------------------- input sets


def _find(root, patterns):
    seen, out = set(), []
    for pat in patterns:
        for p in sorted(Path(root).rglob(pat)):
            key = str(p).removesuffix(".xz")
            if p.is_file() and key not in seen:
                seen.add(key)
                out.append(p)
    return out


def input_files(which, repo, corpus=None):
    """[(kind, path or synthetic name)]."""
    files = []
    if which == "suite":
        root = repo / "examples" / "suite"
        for kind, pats in SUITE_PATTERNS:
            files += [(kind, p) for p in _find(root, pats)]
    elif which == "fixtures":
        data = repo / "tests" / "data"
        files += [("band", p) for p in _find(data, ("*BAND.DAT",)) if "PHON" not in p.name]
        files += [("dos", p) for p in _find(data, ("*DOSS.DAT",))]
        files += [("phonbands", p) for p in _find(data, ("*.PHONBANDS.DAT",))]
        files += [("f25", p) for p in _find(data, ("*.fort.25", "*.f25"))]
        files += [("cube", p) for p in _find(data, ("*.cube", "*.CUBE"))]
    elif which == "corpus":
        for kind, pats in SUITE_PATTERNS:
            files += [(kind, p) for p in _find(corpus, pats)]
    if which == "suite":                              # synthetic trajectories ride with the suite
        files.append(("synthetic", "lammps-like-1000x500"))
        files.append(("synthetic", "lammps-like-256x2000"))
    return files


FILE_KINDS = {"geometry": ("geometry", "trajectory"), "synthetic": ("trajectory-synthetic",)}


def _wanted(kind, sel):
    return not sel or kind in sel or CLASSES.get(kind) in sel


def select_files(files, args, root):
    """The files of one shard: --class, then --files, then --shard K/N (by position, sorted input)."""
    sel = set(args.cls.split(",")) if args.cls else None
    out = []
    for kind, src in files:
        name = str(src.relative_to(root)) if isinstance(src, Path) else src
        if sel and kind not in sel and not any(_wanted(k, sel) for k in FILE_KINDS.get(kind, (kind,))):
            continue
        if args.files and not re.search(args.files, name):
            continue
        out.append((kind, src))
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        out = [f for i, f in enumerate(out) if i % n == k - 1]
    return out


def load_arrays(kind, src):
    if kind == "synthetic":
        n, f = (int(x) for x in str(src).rsplit("-", 1)[1].split("x"))
        return synthetic_trajectory(n, f, seed=n * 7919 + f)
    return arrays_of(kind, src)


# ---------------------------------------------------------------- measurement


def _stats(xs):
    return {"median": round(statistics.median(xs), 4), "min": round(min(xs), 4), "max": round(max(xs), 4)}


def measure_array(conn, tok, combos, codecs, repeat):
    """One record per combination (sizes deterministic; times are medians of ``repeat``)."""
    recs, rt_cache = [], {}
    ref = tok.values
    raw64 = ref.size * 8
    for combo in combos:
        fmt, filt, codec, prec = combo
        rec = {"format": fmt, "filter": filt, "codec": codec, "precision": prec,
               "required_only": required_only(combo, codecs), "raw_float64_bytes": raw64}
        try:
            t0 = time.perf_counter()
            blob, params = encode(tok, fmt, filt, codec, prec, codecs)
            enc = [(time.perf_counter() - t0) * 1e3]
        except Exception as e:                      # an informational path failing is a result
            rec.update(status="error", note=f"{type(e).__name__}: {e}")
            recs.append(rec)
            continue
        if blob is None:
            rec.update(status="n/a", note=params.get("reason"))
            recs.append(rec)
            continue
        for _ in range(repeat - 1):
            t0 = time.perf_counter()
            encode(tok, fmt, filt, codec, prec, codecs)
            enc.append((time.perf_counter() - t0) * 1e3)
        conn.execute("INSERT OR REPLACE INTO bench (id, data) VALUES (1, ?)", (sqlite3.Binary(blob),))
        conn.commit()
        dec, out = [], None
        try:
            for _ in range(repeat):
                t0 = time.perf_counter()
                b = conn.execute("SELECT data FROM bench WHERE id = 1").fetchone()[0]
                out = decode(b, codecs, fmt if fmt in ("npz", "hdf5") else None)
                dec.append((time.perf_counter() - t0) * 1e3)
        except Exception as e:                      # a decoder bug is a result (and fails --selftest)
            rec.update(status="error", note=f"decode {type(e).__name__}: {e}")
            recs.append(rec)
            continue
        streams, _ = to_streams(tok, prec)
        exact = np.array_equal(out, from_streams(dict(streams), prec, params, tok.shape), equal_nan=True)
        if prec not in rt_cache:
            rt_cache[prec] = tok.roundtrip(out)
        ok, nbad, first = rt_cache[prec]
        diff = np.abs(out - ref)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(ref != 0, diff / np.abs(ref), np.where(diff == 0, 0.0, np.inf))
        rec.update(status="ok", stored_bytes=len(blob), ratio_vs_float64=round(len(blob) / raw64, 5),
                   encode_ms=_stats(enc), decode_ms=_stats(dec), bytes_exact=bool(exact),
                   max_abs_err=float(diff.max(initial=0.0)), max_rel_err=float(rel.max(initial=0.0)),
                   printed_roundtrip=bool(ok), printed_mismatches=int(nbad), params=params)
        if first:
            rec["first_mismatch"] = first
        recs.append(rec)
    return recs


def run_inputs(args, codecs, out, repo):
    root = Path(args.corpus) if args.inputs == "corpus" else repo
    files = select_files(input_files(args.inputs, repo, args.corpus), args, root)
    sel = set(args.cls.split(",")) if args.cls else None
    print(f"{len(files)} files selected", file=sys.stderr, flush=True)
    combos = combinations(codecs, _opt_module("h5py") is not None, args.combo or None)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(work / "bench.sqlite")
    conn.execute("CREATE TABLE IF NOT EXISTS bench (id INTEGER PRIMARY KEY, data BLOB)")
    records, files_meta, baseline_bad = [], [], []
    for kind, src in files:
        name = str(src.relative_to(args.corpus if args.inputs == "corpus" else repo)) if isinstance(src, Path) else src
        try:
            arrays = load_arrays(kind, src)
        except Exception as e:
            files_meta.append({"file": name, "kind": kind, "error": f"{type(e).__name__}: {e}"})
            continue
        text_bytes = len(read_text(src).encode("latin-1")) if isinstance(src, Path) else \
            sum(len(t) + 1 for _, _, toks, _ in arrays for t in toks)
        xz_bytes = src.stat().st_size if isinstance(src, Path) and src.name.endswith(".xz") else None
        files_meta.append({"file": name, "kind": kind, "text_bytes": text_bytes, "xz_bytes": xz_bytes,
                           "arrays": len(arrays)})
        for cls_kind, aname, toks, shape in arrays:
            if not toks or not _wanted(cls_kind, sel):
                continue
            tok = Tokens(toks, shape)
            base = tok.roundtrip(tok.values)
            if not base[0]:
                baseline_bad.append({"file": name, "array": aname, "mismatches": base[1], "first": base[2]})
            t0 = time.perf_counter()
            for rec in measure_array(conn, tok, combos, codecs, args.repeat):
                rec.update(file=name, kind=cls_kind, cls=CLASSES[cls_kind], array=aname, shape=list(shape),
                           n_values=len(toks), style=tok.style(), printed_bytes=sum(len(t) + 1 for t in toks))
                records.append(rec)
            print(f"{name} [{aname} {shape}] {time.perf_counter() - t0:.1f} s", file=sys.stderr, flush=True)
    conn.close()
    shutil.rmtree(work, ignore_errors=True)
    return records, files_meta, baseline_bad


def summarize(records, files_meta):
    """Per class (A-D) and per kind x combination: total stored bytes, decode p95, all round trips."""
    text = {}
    for f in files_meta:
        text[f["file"]] = f
    groups = {}
    for r in records:
        if r.get("status") != "ok":
            continue
        for grp in (r["cls"], r["kind"]):
            k = (grp, r["format"], r["filter"], r["codec"], r["precision"])
            g = groups.setdefault(k, {"stored": 0, "raw64": 0, "dec": [], "enc": 0.0, "rt": True, "files": set(),
                                      "req": r["required_only"], "n": 0, "printed": 0})
            _add(g, r)
    rows = []
    most = {}
    for k, g in groups.items():
        most[k[0]] = max(most.get(k[0], 0), g["n"])
    for k, g in groups.items():
        # whole-file text and .xz only where the file is the array (classes A and D)
        whole = k[0] in ("A", "D", "band", "dos", "f25", "phonbands", "cube")
        tb = sum(text[f]["text_bytes"] or 0 for f in g["files"] if f in text) if whole else None
        xb = sum(text[f]["xz_bytes"] or 0 for f in g["files"] if f in text) if whole else None
        d = sorted(g["dec"])
        p95 = d[min(len(d) - 1, int(math.ceil(0.95 * len(d))) - 1)]
        rows.append({"group": k[0], "format": k[1], "filter": k[2], "codec": k[3], "precision": k[4],
                     "arrays": g["n"], "complete": g["n"] == most[k[0]], "stored_bytes": g["stored"], "printed_bytes": g["printed"],
                     "ratio_vs_printed": round(g["stored"] / g["printed"], 5) if g["printed"] else None,
                     "text_bytes": tb or None, "xz_bytes": xb or None,
                     "ratio_vs_xz": round(g["stored"] / xb, 4) if xb else None,
                     "decode_p95_ms": round(p95, 3), "decode_max_ms": round(d[-1], 3),
                     "encode_total_ms": round(g["enc"], 1), "printed_roundtrip_all": g["rt"],
                     "required_only": g["req"]})
    rows.sort(key=lambda r: (len(r["group"]) > 1, r["group"], not (r["complete"] and r["printed_roundtrip_all"]),
                             r["stored_bytes"]))
    return rows


def _add(g, r):
    g["stored"] += r["stored_bytes"]
    g["raw64"] += r["raw_float64_bytes"]
    g["dec"].append(r["decode_ms"]["median"])
    g["enc"] += r["encode_ms"]["median"]
    g["rt"] = g["rt"] and r["printed_roundtrip"]
    g["files"].add(r["file"])
    g["printed"] += r["printed_bytes"]
    g["n"] += 1


def write_summary(out, rows):
    cols = ["group", "format", "filter", "codec", "precision", "arrays", "complete", "stored_bytes", "printed_bytes",
            "ratio_vs_printed", "text_bytes", "xz_bytes", "ratio_vs_xz", "decode_p95_ms", "decode_max_ms", "encode_total_ms",
            "printed_roundtrip_all", "required_only"]
    with open(out / "summary.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join("" if r[c] is None else str(r[c]) for c in cols) + "\n")


def run_merge(dirs, out):
    """One summary.tsv over several shards' bench.json (or bench.json.xz); merged.json keeps the files."""
    records, files_meta, baseline, shards = [], [], [], []
    for d in dirs:
        p, px = Path(d) / "bench.json", Path(d) / "bench.json.xz"
        data = json.loads(p.read_text() if p.exists() else lzma.decompress(px.read_bytes()))
        records += data["records"]
        files_meta += data["files"]
        baseline += data["baseline_printed_mismatch"]
        shards.append({"dir": str(d), "inputs": data["inputs"], "repeat": data["repeat"], "files": len(data["files"]),
                       "records": len(data["records"])})
    write_summary(out, summarize(records, files_meta))
    write_json(out / "merged.json", {"shards": shards, "files": files_meta, "records": len(records),
                                     "baseline_printed_mismatch": baseline, "tool_version": TOOL_VERSION})
    return len(records), len(files_meta), baseline


def _cpu_seconds():
    try:
        import resource
    except ImportError:
        return None
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"self": round(s.ru_utime + s.ru_stime, 1), "children": round(c.ru_utime + c.ru_stime, 1),
            "max_rss_mb": round(s.ru_maxrss / 1024, 1)}


# ---------------------------------------------------------------- environment, --out checks


def _loadavg():
    try:
        return list(os.getloadavg())
    except OSError:
        return None


def env_info(repo):
    cpu = ""
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    head = None
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=30).stdout.strip() or None
    except Exception:
        pass
    probe = sqlite3.connect(":memory:")
    lim = probe.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) if hasattr(probe, "getlimit") else None
    probe.close()
    return {"python": sys.version.split()[0], "executable": sys.executable, "numpy": np.__version__,
            "sqlite": sqlite3.sqlite_version, "sqlite_limit_length": lim, "zlib": zlib.ZLIB_RUNTIME_VERSION, "cpu": cpu, "cores": os.cpu_count(),
            "base": head, "optional": optional_status(), "tool_version": TOOL_VERSION}


def _fstype(path):
    best, fs = "", ""
    try:
        for ln in Path("/proc/mounts").read_text().splitlines():
            parts = ln.split()
            mnt = parts[1].replace("\\040", " ")
            if (str(path) == mnt or str(path).startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best):
                best, fs = mnt, parts[2]
    except OSError:
        pass
    return fs


def check_out(out, repo, corpus, allow_ram):
    out = Path(out).resolve()
    for root in [repo] + ([Path(corpus).resolve()] if corpus else []):
        root = Path(root).resolve()
        if out == root or root in out.parents:
            sys.exit(f"--out {out} is inside {root}: refused")
    ram = _fstype(out) in ("tmpfs", "ramfs") or any(str(out).startswith(r) for r in ("/tmp/", "/dev/shm/"))
    if ram and not allow_ram:
        sys.exit(f"--out {out} is on a RAM file system: refused (--allow-ram for indicative cloud runs)")
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


# ---------------------------------------------------------------- --selftest


def selftest_arrays():
    rng = np.random.default_rng(117)
    out = []
    k = np.linspace(0, 2.5, 120)
    bands = np.sort(rng.normal(0, 0.5, 12))[None] + 0.3 * np.cos(np.outer(k, np.arange(1, 13)))
    tab = np.column_stack([k, bands])
    out.append(("band", "synthetic-band", [_f0(x, 5) for x in tab.ravel()], tab.shape, {}))
    e = np.linspace(-0.8, 0.4, 300)
    dos = np.abs(np.column_stack([e] + [np.exp(-((e - c) / 0.05) ** 2) * 30 for c in (-0.5, -0.1, 0.2)]))
    dos[dos < 1e-30] = 0.0
    dos[:, 0] = e
    out.append(("dos", "synthetic-dos", ["%.4E" % x for x in dos.ravel()], dos.shape, {"qabs": "any"}))
    g = np.linspace(-3, 3, 16)
    r2 = g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2
    cube = 80.0 * np.exp(-3.0 * r2)
    out.append(("cube", "synthetic-cube", [_f0(x, 5) for x in cube.ravel()], cube.shape, {"qabs": None}))
    under = cube.copy()
    under.ravel()[5] = 0.12345e-43                 # float32 normal range ends at 1.2e-38
    out.append(("cube", "synthetic-cube-underflow", [_f0(x, 5) for x in under.ravel()], under.shape,
                {"float32": False, "qabs": None}))
    pos = rng.uniform(-0.5, 0.5, (24, 3))
    pos[3, 1] = -5.100104304186e-17
    out.append(("geometry", "synthetic-geometry", ["%.12E" % x for x in pos.ravel()], pos.shape,
                {"float32": False, "qabs": None}))
    for c, n, toks, shape in synthetic_trajectory(216, 10, seed=3):
        out.append((c, "synthetic-trajectory", toks, shape, {"float32": False}))
    zt = ["-0.00000E+00", "0.00000E+00", "0.12345E+01", "-0.99999E-03"]
    out.append(("band", "signed-zero", zt, (4,), {}))
    out.append(("band", "signed-zero-2d", zt * 3, (3, 4), {}))
    return out


def _f0(x, n):
    if x == 0.0:
        return ("-" if math.copysign(1.0, x) < 0 else "") + "0." + "0" * n + "E+00"
    return Tokens._fmt(Tokens, float(x), ("E0", n, 2, 1), "")


def run_selftest(out, codecs):
    """Every combination: bytes exact through filter and codec; the printed round trip as expected
    (float64 and the decimal forms lossless; float32 lossless only within its digits and range)."""
    combos = combinations(codecs, _opt_module("h5py") is not None)
    fails = []
    db = (out / "selftest.sqlite") if out else ":memory:"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE IF NOT EXISTS bench (id INTEGER PRIMARY KEY, data BLOB)")
    n = 0
    for cls_kind, name, toks, shape, expect in selftest_arrays():
        tok = Tokens(toks, shape)
        if not tok.roundtrip(tok.values)[0]:
            fails.append(f"{name}: the float64 parse does not print back ({tok.roundtrip(tok.values)[2]})")
        for rec in measure_array(conn, tok, combos, codecs, 1):
            n += 1
            prec = rec["precision"]
            want = expect.get(prec, True)
            if want == "any":
                continue
            if rec["status"] == "n/a":
                if want is not None:
                    fails.append(f"{name} {prec}: n/a ({rec.get('note')})")
                continue
            if rec["status"] != "ok":
                fails.append(f"{name} {'/'.join((rec['format'], rec['filter'], rec['codec'], prec))}: "
                             f"{rec.get('note')}")
                continue
            if not rec["bytes_exact"]:
                fails.append(f"{name} {rec['format']}/{rec['filter']}/{rec['codec']}/{prec}: not bytes exact")
            if want is None:
                fails.append(f"{name} {prec}: expected n/a, got a result")
            elif rec["printed_roundtrip"] != want:
                fails.append(f"{name} {rec['format']}/{rec['filter']}/{rec['codec']}/{prec}: printed round trip "
                             f"{rec['printed_roundtrip']}, expected {want}")
    # the decoder refuses pickled or non-numeric payloads
    bio = io.BytesIO()
    np.save(bio, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    h = json.dumps({"p": "float64", "q": {}, "f": "none", "c": "none", "fmt": "npy", "shape": [1],
                    "s": [["v", "|O", [1]]]}).encode()
    for bad in (MAGIC + len(h).to_bytes(4, "little") + h + bio.getvalue(),
                MAGIC + len(h).to_bytes(4, "little") + h.replace(b'"npy"', b'"raw"') + b"\0" * 8):
        try:
            decode(bad, codecs)
            fails.append("an object-dtype BLOB decoded")
        except ValueError:
            pass
    conn.close()
    if out:
        (out / "selftest.sqlite").unlink(missing_ok=True)
    return n, fails


# ---------------------------------------------------------------- --build-db, --f5-probe (need --repo)


def _hydrated_copy(src_root, dst):
    """A copy of the folder tree with every .xz decompressed beside it (the .xz left out)."""
    for p in sorted(Path(src_root).rglob("*")):
        rel = p.relative_to(src_root)
        if p.is_dir():
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if p.name.endswith(".xz"):
            target.with_name(p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        else:
            shutil.copy2(p, target)


ARRAYS_DDL = """
CREATE TABLE IF NOT EXISTS property_arrays (
    array_id INTEGER PRIMARY KEY AUTOINCREMENT,
    material_id TEXT NOT NULL, calc_id TEXT, property_name TEXT NOT NULL,
    dtype TEXT, shape TEXT, codec TEXT, precision TEXT, bound TEXT, sha256 TEXT, data BLOB NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS idx_property_arrays_key
    ON property_arrays (material_id, ifnull(calc_id, ''), property_name);
"""


def run_build_db(args, codecs, out, repo):
    import hashlib
    py = sys.executable
    work = out / "work-build"
    shutil.rmtree(work, ignore_errors=True)
    tree = work / "tree"
    if args.inputs == "corpus":
        sys.exit("--build-db on the corpus: pass --inputs suite, or copy the corpus folders to a scratch "
                 "folder and pass it as --build-tree")
    src = Path(args.build_tree) if args.build_tree else repo / "examples" / "suite"
    _hydrated_copy(src, tree)
    db = work / "materials.db"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen")
    t0 = time.perf_counter()
    r = subprocess.run([py, str(repo / "mace_cli"), "analyze", "--extract-properties", str(tree), "--register",
                        "--db-path", str(db)], cwd=work, env=env, capture_output=True, text=True, timeout=7200)
    build_s = time.perf_counter() - t0
    res = {"build_seconds": round(build_s, 2), "build_rc": r.returncode, "build_tail": r.stderr[-2000:],
           "db_bytes": db.stat().st_size if db.exists() else None}
    if db.exists():
        c = sqlite3.connect(db)
        c.execute("VACUUM")
        c.close()
        res["db_bytes_vacuum"] = db.stat().st_size
    combos = [tuple(x.split("/")) for x in (args.combo or ["npy/none/zlib-6/float64"])]
    files = [(k, p) for k, p in input_files("corpus", repo, tree) if k != "geometry"]
    res["combos"] = {}
    for combo in combos:
        fmt, filt, codec, prec = combo
        cdb = work / f"arrays-{'_'.join(combo).replace('+', 'p')}.db"
        if db.exists():
            shutil.copy2(db, cdb)
        c = sqlite3.connect(cdb)
        c.executescript(ARRAYS_DDL)
        n, parse_s, enc_s = 0, 0.0, 0.0
        for kind, p in files:
            t0 = time.perf_counter()
            parsed = [(ck, an, Tokens(tk, sh)) for ck, an, tk, sh in arrays_of(kind, p)]
            parse_s += time.perf_counter() - t0       # the tool's own text parse (the extractor parses anyway)
            t0 = time.perf_counter()
            for cls_kind, aname, tok in parsed:
                shape = tok.shape
                blob, params = encode(tok, fmt, filt, codec, prec, codecs)
                if blob is None:
                    continue
                c.execute("INSERT OR REPLACE INTO property_arrays (material_id, calc_id, property_name, dtype, "
                          "shape, codec, precision, bound, sha256, data) VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)",
                          (str(p.relative_to(tree)), f"{cls_kind}:{aname}", prec, json.dumps(list(shape)), codec,
                           prec, json.dumps(params), hashlib.sha256(tok.values.tobytes()).hexdigest(),
                           sqlite3.Binary(blob)))
                n += 1
            enc_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        c.commit()
        enc_s += time.perf_counter() - t0
        size = cdb.stat().st_size
        c.execute("VACUUM")
        c.close()
        loads = gui_loads(repo, tree, cdb, files, codecs, args.repeat)
        res["combos"]["/".join(combo)] = {"arrays": n, "encode_insert_seconds": round(enc_s, 2),
                                          "tool_parse_seconds": round(parse_s, 2),
                                          "build_delta_pct": round(100 * enc_s / build_s, 2) if build_s else None,
                                          "db_bytes": size, "db_bytes_vacuum": cdb.stat().st_size, "gui_load": loads}
    shutil.rmtree(work, ignore_errors=True)
    return res


def gui_loads(repo, tree, cdb, files, codecs, repeat):
    """From the file (the GUI's reader today) vs from the DB (SELECT + decode), medians in ms."""
    sys.path.insert(0, str(repo))
    out = []
    try:
        from mace.gui import results
        from mace.orbitals import cube as _cube
    except Exception as e:
        return [{"error": f"{type(e).__name__}: {e}"}]
    readers = {"band": lambda p: results.band_data(p), "dos": lambda p: results.dos_data(p),
               "cube": lambda p: _cube.read_cube(p)}
    c = sqlite3.connect(cdb)
    for kind, p in files:
        if kind not in readers:
            continue
        rel = str(p.relative_to(tree))
        rows = c.execute("SELECT data, codec FROM property_arrays WHERE material_id = ?", (rel,)).fetchall()
        ff, fd = [], []
        err = None
        for _ in range(repeat):
            t0 = time.perf_counter()
            try:
                readers[kind](p)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                break
            ff.append((time.perf_counter() - t0) * 1e3)
        for _ in range(repeat):
            t0 = time.perf_counter()
            for (blob, codec) in c.execute("SELECT data, codec FROM property_arrays WHERE material_id = ?", (rel,)):
                decode(blob, codecs, codec if codec in ("npz", "hdf5") else None)
            fd.append((time.perf_counter() - t0) * 1e3)
        out.append({"file": rel, "kind": kind, "arrays": len(rows), "from_file_ms": _stats(ff) if ff else None,
                    "from_db_decode_ms": _stats(fd), "from_file_error": err})
    c.close()
    return out


F5_READERS = r'''
import json, sqlite3, sys
from pathlib import Path
db, mid, cid, name, root = sys.argv[1:6]
sys.path.insert(0, root)
res = {}
def has_bytes(x):
    if isinstance(x, (bytes, bytearray, memoryview)):
        return True
    if isinstance(x, dict):
        return any(has_bytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return any(has_bytes(v) for v in x)
    return False
def run(label, fn):
    try:
        v = fn()
    except (ImportError, AttributeError) as e:
        res[label] = {"status": "absent", "error": f"{type(e).__name__}: {e}"}
        return
    except Exception as e:
        res[label] = {"status": "exception", "error": f"{type(e).__name__}: {e}"}
        return
    r = {"status": "ok", "bytes_in_result": has_bytes(v)}
    try:
        json.dumps(v)
        r["json_dumps"] = "ok"
    except Exception as e:
        r["json_dumps"] = f"{type(e).__name__}: {e}"
    names = []
    def walk(x):
        if isinstance(x, dict):
            if x.get("property_name") == name or x.get("name") == name:
                names.append({k: (f"<{type(w).__name__} {len(w)}>" if isinstance(w, (bytes, str)) and len(w) > 60
                                  else w) for k, w in x.items() if k in ("property_value", "property_value_text",
                                                                          "value", "text", "display")})
            for w in x.values():
                walk(w)
        elif isinstance(x, (list, tuple)):
            for w in x:
                walk(w)
    walk(v)
    r["array_row"] = names[:2]
    res[label] = r
def conn():
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    return c
def r_mdb():
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(db, ase_db_path=db + ".ase.db").get_material_properties(mid)
def r_gui_material():
    from mace.gui import db as g
    return g.material(Path(db), mid)
def r_rows_of():
    from mace.gui import properties_routes as pr
    return pr._rows_of(conn(), {"material_id": mid, "calc_id": cid})[0]
def r_stored_values():
    from mace.properties import registry
    return registry.stored_values(conn(), cid)
def r_light_values():
    from mace.properties import reference
    return reference.light_values(conn(), [cid])
def r_export_values():
    from mace.utils import db_export_values as d
    return d.property_values(conn(), [mid], None)
def r_export_values_named():
    from mace.utils import db_export_values as d
    return d.property_values(conn(), [mid], [name])
def r_gui_export_json():
    from mace.gui import db as g
    return g.export(Path(db), "json").decode()
def r_population():
    from mace.utils.population_analysis_processor import process_material_population_analysis
    return process_material_population_analysis(mid, db)
for label, fn in [("MaterialDatabase.get_material_properties", r_mdb), ("gui.db.material", r_gui_material),
                  ("gui.properties_routes._rows_of", r_rows_of), ("properties.registry.stored_values", r_stored_values),
                  ("properties.reference.light_values", r_light_values),
                  ("utils.db_export_values.property_values", r_export_values),
                  ("utils.db_export_values.property_values(named)", r_export_values_named),
                  ("gui.db.export(json)", r_gui_export_json),
                  ("population_analysis_processor.process_material_population_analysis", r_population)]:
    run(label, fn)
print(json.dumps(res, sort_keys=True))
'''


def run_f5_probe(args, out, repo):
    """S1 (BLOB in property_blobs.property_value_text), S2 (a BLOB column in property_blobs), S3 (a
    property_arrays table): the readers of --repo (and of --v116) on each variant, plus the affinity
    facts. A copy per variant; no product code is changed."""
    work = out / "work-f5"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen")
    base = work / "base.db"
    make = r'''
import sys, json
sys.path.insert(0, sys.argv[2])
from mace.database.materials import MaterialDatabase
db = MaterialDatabase(sys.argv[1], ase_db_path=sys.argv[1] + ".ase.db")
mid = db.create_material("probe_mat", "C2", 227, "CRYSTAL")
cid = db.create_calculation(mid, "BAND")
db.store_material_property(mid, "band_gap", 5.5, "electronic", calc_id=cid, property_unit="eV")
db.store_material_property(mid, "electronic_classification", "insulator", "electronic", calc_id=cid)
db.store_material_property(mid, "neighbor_analysis", {"pairs": [[1, 2, 1.54]]}, "structural", calc_id=cid, blob=True)
print(json.dumps([mid, cid]))
'''
    r = subprocess.run([sys.executable, "-c", make, str(base), str(repo)], env=env, capture_output=True, text=True,
                       cwd=work, timeout=600)
    if r.returncode:
        return {"error": r.stderr[-3000:]}
    mid, cid = json.loads(r.stdout.strip().splitlines()[-1])
    name = "band_eigenvalues_array"
    blob = MAGIC + zlib.compress(np.linspace(-1, 1, 1000).astype("<f4").tobytes(), 6)
    variants = {}
    for v in ("S0", "S1", "S2", "S3"):
        p = work / f"{v}.db"
        shutil.copy2(base, p)
        c = sqlite3.connect(p)
        if v == "S1":
            c.execute("INSERT INTO property_blobs (material_id, calc_id, property_category, property_name, "
                      "property_value_text, property_unit, extracted_at, extractor_script) VALUES "
                      "(?, ?, 'band_structure', ?, ?, 'Ha', '2026-10-31', 'bench')", (mid, cid, name, blob))
        elif v == "S2":
            c.execute("ALTER TABLE property_blobs ADD COLUMN property_value_blob BLOB")
            c.execute("INSERT INTO property_blobs (material_id, calc_id, property_category, property_name, "
                      "property_value_text, property_value_blob, property_unit, extracted_at, extractor_script) "
                      "VALUES (?, ?, 'band_structure', ?, NULL, ?, 'Ha', '2026-10-31', 'bench')",
                      (mid, cid, name, blob))
        elif v == "S3":
            c.executescript(ARRAYS_DDL)
            c.execute("INSERT INTO property_arrays (material_id, calc_id, property_name, dtype, shape, codec, "
                      "precision, data) VALUES (?, ?, ?, '<f4', '[1000]', 'zlib-6', 'float32', ?)",
                      (mid, cid, name, blob))
        if v == "S1":
            variants["S1_typeof"] = c.execute("SELECT typeof(property_value_text) FROM property_blobs "
                                              "WHERE property_name = ?", (name,)).fetchone()[0]
        c.commit()
        c.close()
        for label, root in (("1.1.7", repo), ("1.1.6", Path(args.v116) if args.v116 else None)):
            if root is None:
                continue
            q = work / f"{v}-{label}.db"
            shutil.copy2(p, q)                       # each reader set on its own copy
            r = subprocess.run([sys.executable, "-c", F5_READERS, str(q), mid, cid, name, str(root)], env=env,
                               capture_output=True, text=True, cwd=work, timeout=600)
            try:
                variants[f"{v}@{label}"] = json.loads(r.stdout.strip().splitlines()[-1])
            except Exception:
                variants[f"{v}@{label}"] = {"error": r.stderr[-3000:]}
    shutil.rmtree(work, ignore_errors=True)
    return {"affinity": affinity_probe(), "variants": variants, "material_id": mid, "calc_id": cid,
            "array_name": name}


def affinity_probe():
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    c.execute("INSERT INTO t (v) VALUES (?)", (b"\x00\x01zlib",))
    c.execute("INSERT INTO t (v) VALUES (?)", (1.5,))
    c.execute("INSERT INTO t (v) VALUES (?)", ("x",))
    rows = [(r[0], type(r[1]).__name__) for r in c.execute("SELECT typeof(v), v FROM t ORDER BY id")]
    lim = c.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) if hasattr(c, "getlimit") else None
    c.close()
    return {"bytes": rows[0], "float": rows[1], "str": rows[2], "limit_length": lim,
            "blobopen": hasattr(sqlite3.Connection, "blobopen"), "sqlite": sqlite3.sqlite_version}


# ---------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--inputs", choices=("suite", "fixtures", "corpus"))
    ap.add_argument("--corpus", help="corpus root (read-only; with --inputs corpus)")
    ap.add_argument("--build-db", action="store_true", help="DB build time, DB size, GUI load (needs --repo)")
    ap.add_argument("--build-tree", help="with --build-db: a scratch copy of the folders to build from")
    ap.add_argument("--f5-probe", action="store_true", help="readers on S1/S2/S3 variants (needs --repo)")
    ap.add_argument("--v116", help="with --f5-probe: a `git archive v1.1.6` extraction")
    ap.add_argument("--combo", action="append", help="FORMAT/FILTER/CODEC/PRECISION (regex allowed); repeat")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--class", dest="cls", help="with --inputs: classes A-D or kinds, comma-separated (shards)")
    ap.add_argument("--files", help="with --inputs: a regex searched in each file's relative name (shards)")
    ap.add_argument("--shard", help="with --inputs: K/N keeps every N-th selected file from the K-th")
    ap.add_argument("--merge", nargs="+", metavar="DIR", help="sum shards' bench.json into one summary.tsv")
    ap.add_argument("--out", help="output folder (required except for --selftest)")
    ap.add_argument("--allow-ram", action="store_true", help="allow --out on /tmp or tmpfs (indicative)")
    ap.add_argument("--repo", default=str(REPO_GUESS), help="the MACE checkout (default: this file's)")
    a = ap.parse_args(argv)
    repo = Path(a.repo).resolve()
    if not (repo / "mace_cli").is_file():
        ap.error(f"--repo {repo} is not a MACE checkout (no mace_cli)")
    codecs = codec_table()
    if a.inputs == "corpus" and not a.corpus:
        ap.error("--inputs corpus needs --corpus DIR")
    if a.corpus and a.inputs != "corpus":
        ap.error("--corpus only with --inputs corpus")
    if not (a.selftest or a.inputs or a.f5_probe or a.merge):
        ap.error("nothing to do: --selftest, --inputs, --f5-probe or --merge")
    if (a.cls or a.files or a.shard) and not a.inputs:
        ap.error("--class, --files and --shard only with --inputs")
    if a.cls and not set(a.cls.split(",")) <= set(CLASSES) | set("ABCD") | {"synthetic"}:
        ap.error(f"--class {a.cls}: classes A-D or kinds {', '.join(sorted(CLASSES))}, synthetic")
    if a.shard and (not re.fullmatch(r"[1-9]\d*/[1-9]\d*", a.shard)
                    or int(a.shard.split("/")[0]) > int(a.shard.split("/")[1])):
        ap.error("--shard K/N with 1 <= K <= N")
    if (a.inputs or a.f5_probe or a.merge) and not a.out:
        ap.error("--out is required")
    out = check_out(a.out, repo, a.corpus, a.allow_ram) if a.out else None
    load0 = _loadavg()
    rc = 0
    env = env_info(repo)
    if a.selftest:
        t0 = time.perf_counter()
        n, fails = run_selftest(out, codecs)
        for f in fails:
            print("FAIL", f)
        print(f"selftest: {n} records, {len(fails)} failures, {time.perf_counter() - t0:.1f} s; "
              f"codecs {', '.join(sorted(codecs))}")
        rc = 1 if fails else 0
        if out:
            write_json(out / "selftest.json", {"records": n, "failures": fails, "codecs": sorted(codecs)})
    if a.inputs:
        t0 = time.perf_counter()
        records, files_meta, baseline_bad = run_inputs(a, codecs, out, repo)
        records.sort(key=lambda r: (r["file"], r["array"], r["format"], r["filter"], r["codec"], r["precision"]))
        rows = summarize(records, files_meta)
        res = {"inputs": a.inputs, "repeat": a.repeat, "files": files_meta, "records": records,
               "baseline_printed_mismatch": baseline_bad, "tool_version": TOOL_VERSION}
        if a.build_db:
            res["build_db"] = run_build_db(a, codecs, out, repo)
        write_json(out / "bench.json", res)
        write_summary(out, rows)
        env["wall_seconds_inputs"] = round(time.perf_counter() - t0, 1)
        errors = [r for r in records if r.get("status") == "error" and r["required_only"]]
        lossy_lossless = [r for r in records if r.get("status") == "ok" and not r["bytes_exact"]]
        print(f"{a.inputs}: {len(files_meta)} files, {len(records)} records, "
              f"{len(baseline_bad)} arrays whose float64 parse does not print back, {len(errors)} errors, "
              f"{len(lossy_lossless)} not bytes exact; {out}")
        if baseline_bad or errors or lossy_lossless:
            rc = 1
    if a.f5_probe:
        f5 = run_f5_probe(a, out, repo)
        write_json(out / "f5.json", f5)
        print(f"f5: {out / 'f5.json'}")
    if a.merge:
        n, nf, bad = run_merge(a.merge, out)
        print(f"merge: {len(a.merge)} shards, {nf} files, {n} records, {len(bad)} baseline mismatches; {out}")
        rc = rc or (1 if bad else 0)
    if out:
        env.update(load_before=load0, load_after=_loadavg(), cpu_seconds=_cpu_seconds(),
                   shard={"class": a.cls, "files": a.files, "shard": a.shard, "combo": a.combo})
        write_json(out / "env.json", env)
    return rc


if __name__ == "__main__":
    sys.exit(main())
