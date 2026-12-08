"""Golden item 13: the final structure each of the five output readers gives.

Every corpus .out (test/**) and every suite output (examples/suite, .out and
.out.xz) is read by the five readers that each decide what "the structure of
this output" is; the readers disagree on some files and that is the point:

    cif       Crystal_d12/CrystalOutToCif.py CrystalOutToCifConverter(None):
              CrystalOutputParser(out).parse(), origin_shift and calc_type as
              convert_file builds them, then extract_best_geometry. The cell
              is the primitive cell and the atoms are "coordinates", the
              default (non --preserve-symmetry) route of write_cif_file;
              nothing is written.
    recovery  mace/recovery/opt_geometry.py: optimization_points(text,
              source=<file name>), best_point (what recovery.py:1112 uses),
              the last point, and header_geometry. Asymmetric unit in the
              crystallographic cell, no operators: recorded as given (p1 false).
    bz        Crystal_d3/d3_bz.py structure_of(out). Its "fractional" positions
              are Angstrom along a non-periodic direction (as CRYSTAL prints a
              slab, a polymer); the record converts them that way and keeps
              the raw ones in extra.positions_raw. recovery's atoms are
              converted as fractional along all three rows (the reader knows
              no dimensionality), the raw ones are in extra.positions_raw.
    ions      mace/utils/ion_fragments.py final_structure(text).
    gui       mace/gui/structures.py read_out_frames(out) and the last frame
              (what read_out(path, frame=-1) returns). read_out itself builds
              the viewer payload through ase and spglib; the structure it
              passes there (cell, cart, numbers, pbc) is recorded without the
              payload. The reader needs ase (cellpar_to_cell), so every case
              requires it, and its numbers are rounded to 9 decimals (pin()):
              ase and numpy builds differ in the last digits and in the
              round-off noise around zero.

Each reader's result is one record {status: ok|none|raised, message,
lattice, pbc, species, positions, n_atoms, p1, extra}; lattice rows of a
non-periodic direction are null, positions are P1 Cartesian Angstrom,
computed from the reader's own cell and coordinates in plain Python floats
(no numpy arithmetic), so the record does not depend on the numpy build.
A reader that returns None or raises records that instead.

compare.json, for every pair of readers (the five, recovery's best point):
same_n_atoms, same_species_order, same_pbc, lattice_max_diff (largest
absolute difference of a lattice component, over the rows both give),
position_max_diff (Angstrom), and the readers that gave nothing. Atoms are
matched by species and nearest position: each atom of the first reader in
order takes the unused atom of the same species of the second reader with
the smallest distance, the distance being the shortest over lattice
translations (the first reader's periodic directions; the fractional
difference is rounded to the nearest whole translation and its 2^n floor and
ceil neighbors are tried). Without the same species counts the position
difference is null.

Inputs: corpus files are read in place under the read-only test/; a suite
output is decompressed with its same-stem siblings into <workdir>/s/.
"""
import contextlib
import io
import json
import lzma
import math
import os
import shutil
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path

ITEM = 13
TITLE = "the final structure from each of the five output readers, and how they compare"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 300
CORPUS = True

SUITE = Path("examples") / "suite"
READERS = ("cif", "recovery", "bz", "ions", "gui")
VARIANT = "final"
REQUIRES = ("ase",)             # the gui reader (cellpar_to_cell)


# ---------------------------------------------------------------- cases

def cases(ctx):
    out = []
    if ctx.corpus is not None:
        for path in sorted(Path(ctx.corpus).rglob("*.out"), key=lambda p: p.relative_to(ctx.corpus).as_posix()):
            if path.is_file():
                rel = path.relative_to(ctx.corpus).as_posix()
                out.append(Case(case_id_from_path(rel, VARIANT), "corpus", {"path": rel, "xz": False}, REQUIRES))
    suite = Path(ctx.repo) / SUITE
    found = []
    for path in suite.rglob("*.out*"):
        if path.is_file() and (path.name.endswith(".out") or path.name.endswith(".out.xz")):
            found.append(path.relative_to(suite).as_posix())
    for rel in sorted(found):
        plain = rel[:-3] if rel.endswith(".xz") else rel
        out.append(Case(case_id_from_path("suite/" + plain, VARIANT), "repo",
                        {"path": SUITE.as_posix() + "/" + rel, "xz": rel.endswith(".xz")}, REQUIRES))
    return out


# ---------------------------------------------------------------- plain-float geometry

def _sum(values):
    """Left-to-right float sum. The builtin sum() adds floats with compensated
    summation from Python 3.12 on, so its last digit differs from 3.11's."""
    total = 0.0
    for v in values:
        total += v
    return total


def pin(rows):
    """Rows of floats rounded to 9 decimals (1e-9 Angstrom), -0.0 as 0.0. The
    gui reader's cell comes from ase's cellpar_to_cell and its Cartesian
    positions from numpy matrix products; their last digits, and the round-off
    noise around zero (1e-16), differ between numpy builds (MKL, OpenBLAS,
    numpy 1.26 and 2.x), so the record holds the one representation that does
    not."""
    return [[round(float(x), 9) + 0.0 for x in row] for row in rows]


def lattice_rows(a, b, c, alpha, beta, gamma):
    """Lattice vectors (rows, Angstrom) from cell parameters, a along x, b in
    the xy plane, in plain floats."""
    a, b, c, alpha, beta, gamma = (float(x) for x in (a, b, c, alpha, beta, gamma))
    al, be, ga = (math.radians(x) for x in (alpha, beta, gamma))
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return [[a, 0.0, 0.0], [b * math.cos(ga), b * math.sin(ga), 0.0], [cx, cy, cz]]


def plain_rows(rows):
    return [[float(x) for x in row] for row in rows]


def frac_to_cart(frac, rows):
    """Cartesian position of a fractional coordinate: sum of f_i * row_i."""
    return [_sum(float(frac[i]) * float(rows[i][k]) for i in range(3)) for k in range(3)]


def mixed_to_cart(coord, rows, pbc):
    """A coordinate that is fractional along periodic directions and Angstrom
    along the others (CRYSTAL prints a slab as X/A Y/B Z(A), a polymer as
    X/A Y(A) Z(A), a molecule as X(A) Y(A) Z(A)); the periodic directions are
    the first ones, so each periodic coordinate multiplies its own row."""
    out = [0.0, 0.0, 0.0]
    for i in range(3):
        v = float(coord[i])
        if pbc[i]:
            for k in range(3):
                out[k] += v * float(rows[i][k])
        else:
            out[i] += v
    return out


def pbc_of_dim(dim):
    return [i < dim for i in range(3)]


def dim_of_text(text):
    """The dimensionality as the cif reader's parser names it."""
    return {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "MOLECULE": 0}.get(text)


def species_of(numbers):
    from mace.codes.crystal.d12.CrystalOutToCif import CrystalOutToCifConverter
    from mace.codes.crystal.d12.d12_constants import ATOMIC_NUMBER_TO_SYMBOL
    out = []
    for n in numbers:
        z = int(n)
        z = z - 200 if z > 200 else z
        out.append(CrystalOutToCifConverter.format_element_symbol(ATOMIC_NUMBER_TO_SYMBOL.get(z, "X%d" % int(n))))
    return out


def record(status, message=None, lattice=None, pbc=None, species=None, positions=None, p1=True, extra=None):
    return {"status": status, "message": message, "lattice": lattice, "pbc": pbc, "species": species,
            "positions": positions, "n_atoms": None if species is None else len(species), "p1": p1,
            "extra": extra or {}}


def masked_lattice(rows, pbc):
    """Rows of the non-periodic directions become null."""
    if rows is None:
        return None
    return [plain_rows([r])[0] if p else None for r, p in zip(rows, pbc)]


# ---------------------------------------------------------------- the five readers

def read_cif(path):
    sys_path_fix()
    from mace.codes.crystal.d12.CrystalOutToCif import CrystalOutToCifConverter
    from mace.codes.crystal.d12.d12_parsers import CrystalOutputParser
    conv = CrystalOutToCifConverter(options=None)
    parser = CrystalOutputParser(str(path))
    data = parser.parse()
    content = Path(path).read_text()
    calc_type = conv.detect_calculation_type(content)
    data["origin_shift"] = conv._parse_origin_shift(content)
    geometry = conv.extract_best_geometry(data, calc_type)
    valid, why = conv.validate_geometry(geometry)
    dim_name = geometry.get("dimensionality", "CRYSTAL")
    extra = {"calc_type": calc_type, "dimensionality": dim_name, "spacegroup": geometry.get("spacegroup"),
             "origin_shift": [float(x) for x in geometry.get("origin_shift", ())],
             "primitive_cell": geometry.get("primitive_cell"),
             "conventional_cell": geometry.get("conventional_cell"),
             "n_unique": sum(1 for c in geometry.get("coordinates") or [] if c.get("is_unique", True)),
             "valid": bool(valid), "invalid_reason": why}
    coords = geometry.get("coordinates") or []
    if not coords:
        return record("none", "no coordinates", extra=extra)
    dim = dim_of_text(dim_name)
    cell = geometry.get("primitive_cell") or geometry.get("conventional_cell") or []
    if dim is None or (dim > 0 and len(cell) < 6):
        return record("none", "no cell for dimensionality %s" % dim_name, extra=extra)
    pbc = pbc_of_dim(dim)
    rows = lattice_rows(*[float(x) for x in cell[:6]]) if dim else None
    pos = [mixed_to_cart([c["x"], c["y"], c["z"]], rows or [[0.0] * 3] * 3, pbc) for c in coords]
    return record("ok", lattice=masked_lattice(rows, pbc), pbc=pbc, species=species_of([c["atom_number"] for c in coords]),
                  positions=pos, p1=True, extra=dict(extra, numbers=[int(c["atom_number"]) for c in coords]))


def _geom_record(geom, source_extra):
    rows = lattice_rows(*geom.cell[:6])
    pos = [frac_to_cart(a[1:4], rows) for a in geom.atoms]
    nums = [int(a[0]) for a in geom.atoms]
    source_extra = dict(source_extra, positions_raw=plain_rows([a[1:4] for a in geom.atoms]))
    return record("ok", lattice=plain_rows(rows), pbc=None, species=species_of(nums), positions=pos, p1=False,
                  extra=dict(source_extra, numbers=nums, cell_parameters=[float(x) for x in geom.cell],
                             lattice_letter=geom.lattice))


def read_recovery(path):
    from mace.recovery import opt_geometry as og
    text = Path(path).read_text(errors="replace")
    points = og.optimization_points(text, source=Path(path).name)
    best = og.best_point(points)
    header = og.header_geometry(text)
    last = next((p for p in reversed(points) if p.geometry is not None), None)
    out = {"n_points": len(points), "point_numbers": [p.number for p in points],
           "header": None if header is None else _geom_record(header, {"what": "header"}),
           "last": None if last is None else _geom_record(last.geometry, {
               "what": "last", "number": last.number, "energy": last.energy, "source": last.source}),
           "best": None}
    if best is not None:
        extra = {"what": "best", "number": best.number, "energy": best.energy, "source": best.source}
        out["best"] = (_geom_record(best.geometry, extra) if best.geometry is not None
                       else record("none", "the best point is point 1 (no geometry of its own)", extra=extra))
    return out


def read_bz(path):
    from mace.codes.crystal.d3.d3_bz import structure_of
    with contextlib.redirect_stdout(io.StringIO()):
        res = structure_of(str(path))
    if res is None:
        return record("none", "structure_of returned None")
    dim = int(res["dim"])
    raw = plain_rows(res["cell"].tolist())
    pbc = pbc_of_dim(dim)
    st = res["structure"]
    extra = {"dim": dim, "cell_raw": raw, "structure": st is not None}
    if st is None:
        return record("ok", "cell only (printed lattice vectors)", lattice=masked_lattice(raw, pbc), pbc=pbc, extra=extra)
    frac = st["positions"].tolist()
    nums = [int(n) for n in st["numbers"]]
    extra.update({"geometry": st.get("geometry"), "supercell": st.get("supercell"), "numbers": nums,
                  "expansion": None if st.get("expansion") is None else plain_rows(st["expansion"].tolist()),
                  "W": None if st.get("W") is None else plain_rows(st["W"].tolist())})
    # the "fractional" positions are Angstrom along the non-periodic directions (as CRYSTAL prints them)
    extra["positions_raw"] = plain_rows(frac)
    pos = [mixed_to_cart(f, raw, pbc) for f in frac]
    return record("ok", lattice=masked_lattice(raw, pbc), pbc=pbc, species=species_of(nums), positions=pos,
                  extra=extra)


def read_ions(path):
    from mace.utils.ion_fragments import final_structure
    st = final_structure(Path(path).read_text(errors="replace"))
    if st is None:
        return record("none", "final_structure returned None")
    periodic = list(st["periodic_dirs"])
    pbc = [i in periodic for i in range(3)]
    return record("ok", lattice=masked_lattice(st["cell"], pbc), pbc=pbc, species=[str(s) for s in st["symbols"]],
                  positions=plain_rows(st["xyz"]), extra={"numbers": [int(z) for z in st["z"]]})


def read_gui(path):
    from mace.gui import structures as S
    data = S.read_out_frames(Path(path))
    if not data["frames"]:
        return record("none", "No geometry in this output", extra={"dimensionality": data["dimensionality"]})
    f = data["frames"][-1]
    s = f["structure"]
    pbc = [bool(p) for p in s["pbc"]]
    nums = [int(n) for n in s["numbers"]]
    rows = pin(s["cell"].tolist())
    return record("ok", lattice=masked_lattice(rows, pbc), pbc=pbc, species=species_of(nums),
                  positions=pin(s["cart"].tolist()),
                  extra={"numbers": nums, "energy_au": f["energy_au"], "frame_label": f["label"],
                         "frame_line": f["line"], "n_frames": len(data["frames"]),
                         "dimensionality": data["dimensionality"], "opt_status": data["opt_status"],
                         "origin": pin([s["origin"]])[0] if "origin" in s else None})


def sys_path_fix():
    """The deck generators import their siblings by bare name."""
    import sys
    for sub in ("Crystal_d12", "Crystal_d3"):
        p = str(Path(__file__).resolve().parents[2] / sub)
        if p not in sys.path:
            sys.path.insert(0, p)


def guarded(fn, path):
    """A reader's record, its None, or what it raised: all results."""
    sys_path_fix()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(path)
    except Exception as exc:        # a reader that raises records that
        return record("raised", "%s: %s" % (type(exc).__name__, exc))


# ---------------------------------------------------------------- comparison

def matched_diff(a, b):
    """(largest position difference in Angstrom after matching, or None when
    the species do not agree), see the module docstring."""
    if a["status"] != "ok" or b["status"] != "ok" or not a["positions"] or not b["positions"]:
        return None
    if sorted(a["species"]) != sorted(b["species"]):
        return None
    rows = a["lattice"]
    per = [r is not None for r in (rows or [None] * 3)]
    inv = _inverse([r if r is not None else [0.0, 0.0, 0.0] for r in rows], per) if rows else None
    unused = {}
    for j, sp in enumerate(b["species"]):
        unused.setdefault(sp, []).append(j)
    worst = 0.0
    for i, sp in enumerate(a["species"]):
        p = a["positions"][i]
        best = None
        for j in unused[sp]:
            d = _distance(p, b["positions"][j], rows, inv, per)
            if best is None or d < best[0]:
                best = (d, j)
        worst = max(worst, best[0])
        unused[sp].remove(best[1])
    return worst


def _inverse(rows, per):
    """Fractional coordinates along the periodic rows: solved from the rows
    (Cramer's rule on the periodic subspace via Gram matrix)."""
    idx = [i for i in range(3) if per[i]]
    if not idx:
        return None
    n = len(idx)
    gram = [[_sum(rows[i][k] * rows[j][k] for k in range(3)) for j in idx] for i in idx]
    return idx, rows, _invert(gram, n)


def _invert(m, n):
    a = [list(map(float, row)) + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(m)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(a[r][c]))
        if abs(a[piv][c]) < 1e-12:
            return None
        a[c], a[piv] = a[piv], a[c]
        d = a[c][c]
        a[c] = [x / d for x in a[c]]
        for r in range(n):
            if r != c:
                f = a[r][c]
                a[r] = [x - f * y for x, y in zip(a[r], a[c])]
    return [row[n:] for row in a]


def _distance(p, q, rows, inv, per):
    d = [q[k] - p[k] for k in range(3)]
    if inv is None or inv[2] is None:
        return math.sqrt(_sum(x * x for x in d))
    idx, rws, gi = inv
    dots = [_sum(d[k] * rws[i][k] for k in range(3)) for i in idx]
    frac = [_sum(gi[r][c] * dots[c] for c in range(len(idx))) for r in range(len(idx))]
    best = None
    base = [math.floor(f) for f in frac]
    for mask in range(2 ** len(idx)):
        v = list(d)
        for r, i in enumerate(idx):
            t = base[r] + ((mask >> r) & 1)
            for k in range(3):
                v[k] -= t * rws[i][k]
        dist = math.sqrt(_sum(x * x for x in v))
        if best is None or dist < best:
            best = dist
    return best


def lattice_diff(a, b):
    if a["status"] != "ok" or b["status"] != "ok" or a["lattice"] is None or b["lattice"] is None:
        return None
    worst = None
    for ra, rb in zip(a["lattice"], b["lattice"]):
        if ra is None or rb is None:
            continue
        for x, y in zip(ra, rb):
            d = abs(x - y)
            worst = d if worst is None else max(worst, d)
    return worst


def _round(x):
    return None if x is None else round(x, 9)


def compare(recs):
    """compare.json: every reader pair, recovery by its best point."""
    names = list(READERS)
    nothing = [n for n in names if recs[n]["status"] != "ok"]
    pairs = {}
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            a, b = recs[n1], recs[n2]
            ok = a["status"] == "ok" and b["status"] == "ok"
            pairs["%s-%s" % (n1, n2)] = {
                "both_ok": ok,
                "same_n_atoms": (a["n_atoms"] == b["n_atoms"]) if ok else None,
                "same_species_order": (a["species"] == b["species"]) if ok else None,
                "same_pbc": (a["pbc"] == b["pbc"]) if ok and a["pbc"] is not None and b["pbc"] is not None else None,
                "lattice_max_diff": _round(lattice_diff(a, b)),
                "position_max_diff": _round(matched_diff(a, b)),
            }
    return {"nothing": nothing, "pairs": pairs}


# ---------------------------------------------------------------- produce

def _decompress_suite(ctx, rel):
    src = Path(ctx.repo) / rel
    dst = ctx.workdir / "s" / src.parent.relative_to(Path(ctx.repo) / SUITE)
    dst.mkdir(parents=True, exist_ok=True)
    stem = src.name[:-7] if src.name.endswith(".out.xz") else src.name[:-4]
    for p in sorted(src.parent.iterdir(), key=lambda p: p.name):
        if not p.is_file() or not (p.name == stem or p.name.startswith(stem + ".")):
            continue
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        else:
            shutil.copyfile(str(p), str(dst / p.name))
    return dst / (stem + ".out")


def produce(case, ctx):
    p = case.params
    if case.source == "corpus":
        if not os.statvfs(str(ctx.corpus)).f_flag & os.ST_RDONLY and shutil.which("bwrap"):
            raise RuntimeError("test/ is writable: start corpus runs under `bwrap --dev-bind / / --ro-bind "
                               "<repo>/test <repo>/test --`")
        path = Path(ctx.corpus) / p["path"]
    else:
        path = _decompress_suite(ctx, p["path"])
    recs = {"cif": guarded(read_cif, path), "bz": guarded(read_bz, path), "ions": guarded(read_ions, path),
            "gui": guarded(read_gui, path)}
    rec = guarded(read_recovery, path)
    if "status" in rec:                                    # recovery raised: a plain record
        recs["recovery"] = rec
    else:
        recs["recovery"] = rec["best"] if rec["best"] is not None else record("none", "no optimization point")
    return {"cif.json": recs["cif"], "recovery.json": rec, "bz.json": recs["bz"], "ions.json": recs["ions"],
            "gui.json": recs["gui"], "compare.json": compare(recs)}
