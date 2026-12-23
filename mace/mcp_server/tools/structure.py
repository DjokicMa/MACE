"""Structure tools: read (any format MACE reads), supercells, standard
cells, slabs, Clean/preopt, and the ML potentials preopt can use.

They call the GUI's structure readers and builders (mace.gui.structures,
mace.gui.builders) and ``mace preopt``, so a file made here is the one the
GUI's Build menu or the CLI makes. Writes go through ctx.write_file (new
files directly; replacing a file needs confirm and keeps File History).
"""
from __future__ import annotations

import io
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

READ_SUFFIXES = ".cif, .d12, .out, .xyz, POSCAR/CONTCAR/.vasp, fort.34/.f34/.gui, .mol, .pdb, .gen"
WRITE_FORMATS = {".cif": "cif", ".xyz": "extxyz", ".extxyz": "extxyz", ".vasp": "vasp", ".poscar": "vasp"}
_PATH = {"type": "string", "description": f"Path of the structure file ({READ_SUFFIXES}), relative to the served folder"}
_CIF_SETTING = {"type": "string", "description": "Read as…: the setting a CIF without symmetry operators is in, "
                "instead of the one it names (standard, a choice code such as cab or b2, origin1, origin2, hexagonal, "
                "rhombohedral); the atoms are built again from the file's records"}
_FRAME = {"type": "integer", "default": -1, "description": "for a CRYSTAL .out: the geometry frame (-1 = last)"}
_OUTPUT = {"type": "string", "description": ("Path of the file to write (.cif, .xyz extended XYZ, .vasp/POSCAR); default: "
                                             "<input stem>_<operation>.cif beside the input (.xyz for a "
                                             "molecule, polymer or slab)")}
_SYMPREC = {"type": "number", "minimum": 1e-5, "maximum": 0.5, "default": 1e-3,
            "description": "symmetry tolerance in Å"}
_VACUUM = {"type": "number", "default": 5.0, "description": (
    "Å of empty space between atom surfaces that makes an axis non-periodic in the dimensionality hint "
    "(the GUI's Settings > structure.dimVacuum, mace calc --vacuum-threshold)")}


def register(reg) -> None:
    reg.tool("structure_inspect", (
        "Read a structure file (CIF, D12, a frame of a CRYSTAL output, XYZ, POSCAR, fort.34 and more) and report its "
        "formula, lattice, dimensionality, space group and, for a small structure, every site. Use it before setting up "
        "a calculation or building from the structure. It writes nothing."),
        {"properties": {"path": _PATH, "cif_setting": _CIF_SETTING, "frame": _FRAME,
                        "sites": {"type": "boolean", "description": "list every site (default: up to 500 atoms)"},
                        "symprec": _SYMPREC, "vacuum_threshold": _VACUUM},
         "required": ["path"]},
        title="Inspect a structure", group="structure")(structure_inspect)

    reg.tool("structure_supercell", (
        "Build a supercell of a structure and write it to a new file, as mace supercell does. matrix is three repeats "
        "or a 3x3 integer matrix whose rows are the new vectors in a, b and c. A slab or polymer repeats along its "
        "periodic directions only (structure_vacuum also repeats across the vacuum). It asks before it overwrites a "
        "file."),
        {"properties": {"path": _PATH, "cif_setting": _CIF_SETTING, "matrix": {"type": "array", "minItems": 3, "maxItems": 3,
                                                  "description": "[na, nb, nc] or [[..],[..],[..]]"},
                        "frame": _FRAME, "output": _OUTPUT},
         "required": ["path", "matrix"]},
        title="Supercell", group="structure", writes=True, confirm="on_overwrite")(structure_supercell)

    reg.tool("structure_standardize", (
        "Write a 3D crystal in a standard cell: spglib's primitive or conventional cell, its Niggli-reduced cell, or a "
        "symmetrized cell at symprec. With kind setting it moves a crystal or a slab into another setting, origin or "
        "axes of its own group without changing the structure. It asks before it overwrites a file."),
        {"properties": {"path": _PATH, "cif_setting": _CIF_SETTING, "kind": {"type": "string", "enum": ["primitive", "conventional", "niggli",
                                                                           "symmetrize", "setting"],
                                                                  "description": "the cell to make"},
                        "standardize_setting": {"type": "string", "description": (
                            "kind setting: standard, origin1, origin2, hexagonal, rhombohedral or spglib's choice "
                            "code (cab, b2, ...); structure_inspect lists them under symmetry.settings")},
                        "symprec": _SYMPREC, "frame": _FRAME, "output": _OUTPUT},
         "required": ["path", "kind"]},
        title="Standard cell", group="structure", writes=True, confirm="on_overwrite")(structure_standardize)

    reg.tool("structure_slab", (
        "Cut a slab from a 3D crystal along (hkl) with a number of atomic planes and a vacuum, and write it. With "
        "terminations_only it only lists the distinct terminations and writes no file. It asks before it overwrites a "
        "file."),
        {"properties": {"path": _PATH, "cif_setting": _CIF_SETTING, "hkl": {"type": "array", "items": {"type": "integer"}, "minItems": 3,
                                               "maxItems": 3, "description": "Miller indices of the surface plane"},
                        "layers": {"type": "integer", "minimum": 1, "maximum": 200, "default": 5,
                                   "description": "number of atomic layers"},
                        "vacuum": {"type": "number", "minimum": 0, "maximum": 200, "default": 15.0,
                                   "description": "Å between periodic images along c"},
                        "termination": {"type": "integer", "minimum": 0, "default": 0, "description": (
                            "index of the termination, from structure_slab with terminations_only")},
                        "symmetric": {"type": "boolean", "default": False,
                                      "description": "make the top and bottom surfaces alike"},
                        "terminations_only": {"type": "boolean", "default": False,
                                              "description": "only list the distinct terminations; no file is written"},
                        "frame": _FRAME, "output": _OUTPUT},
         "required": ["path", "hkl"]},
        title="Slab", group="structure", writes=True, confirm="on_overwrite")(structure_slab)

    reg.tool("structure_clean", (
        "Pre-optimize a geometry with mace preopt (springs, GFN-FF, xTB tiers, an ML potential, or auto) and write "
        "<stem>_preopt.cif with its provenance file. It reads CIF and D12 files; mlip_models lists the ML potentials. "
        "The result is a starting geometry, not a result: run a CRYSTAL OPT from it. It asks before it overwrites a "
        "file."),
        {"properties": {"path": {"type": "string", "description": "Path of a .cif or .d12"},
                        "method": {"type": "string", "default": "springs",
                                   "description": "springs, gfnff, auto, or mlip:<model id> (see mlip_models)"},
                        "relax_cell": {"type": "boolean", "default": False,
                                       "description": "relax the cell as well as the atoms"},
                        "keep_symmetry": {"type": "boolean", "default": True,
                                          "description": "keep the space group while relaxing"},
                        "symprec": _SYMPREC,
                        "charge": {"type": "integer", "description": "the total charge (GFN-FF/xTB tiers)"},
                        "uhf": {"type": "integer", "minimum": 0, "default": 0,
                                "description": "unpaired electrons (GFN-FF/xTB tiers)"},
                        "steps": {"type": "integer", "minimum": 1, "maximum": 100000,
                                  "description": "the largest number of optimizer steps"},
                        "time_limit": {"type": "number", "minimum": 1, "maximum": 3600,
                                       "description": "seconds"},
                        "threads": {"type": "integer", "minimum": 1, "maximum": 16,
                                    "description": "number of threads the relaxation uses"},
                        "output_dir": {"type": "string",
                                       "description": "Path of the folder to write to (default: the input's folder)"}},
         "required": ["path"]},
        title="Clean geometry", group="structure", writes=True, confirm="on_overwrite")(structure_clean)

    reg.tool("mlip_models", (
        "List the ML interatomic potentials mace preopt and structure_clean can use, with their licenses and whether "
        "each is ready on this machine. An academic-only model is marked as such. It installs and downloads nothing."),
        {"properties": {}}, title="ML potentials", group="structure")(mlip_models)


# ---------------------------------------------------------------- helpers
def read(ctx, path: str, frame: int = -1, cif_setting: Optional[str] = None) -> Tuple[Path, Dict[str, Any]]:
    """The structure of ``path``; ``cif_setting`` (Read as…): the setting a CIF without symmetry operators is
    in (mace.utils.read_as), refused for any other file with the sentence every route gives."""
    p = ctx.path(path, kind="file")
    from mace.gui import structures as S
    if cif_setting not in (None, ""):
        from mace.utils import read_as
        if p.suffix.lower() not in (".cif", ".mcif"):
            raise ValueError(read_as.FROM_A_RUN.format(what=p.name) if p.suffix.lower() in (".out", ".pwo", ".log")
                             else read_as.NOT_A_CIF.format(name=p.name))
        return p, S.read_cif(p, setting=str(cif_setting))
    d = S.read_structure(p, int(frame))
    if (d.get("source") or {}).get("kind") == "out":        # CRYSTAL's: with the D3, gCP and SRB terms
        from mace.gui import outindex
        d["energy_au"] = outindex.build(p, live=False).opt_energies()[int(frame)]
    return p, d


def _np():
    import numpy as np
    return np


def summary(d: Dict[str, Any], ctx, p: Path, sites: Optional[bool] = None) -> Dict[str, Any]:
    n = len(d.get("numbers") or [])
    comp: Dict[str, int] = {}
    for s in d.get("symbols") or []:
        comp[s] = comp.get(s, 0) + 1
    sym = dict(d.get("symmetry") or {})
    for k in ("equivalent_atoms", "site_symmetry", "multiplicity"):
        if n > ctx.config.max_atoms_listed:
            sym.pop(k, None)
    out = {"path": ctx.show(p), "format": (d.get("source") or {}).get("kind"), "formula": d.get("formula"),
           "reduced_formula": d.get("reduced_formula"), "z": d.get("z"), "n_atoms": n, "composition": comp,
           "dimensionality": d.get("dimensionality"), "pbc": d.get("pbc"), "lattice": d.get("lattice"),
           "cell": d.get("cell"), "symmetry": sym}
    for k in ("n_frames", "frame_label", "energy_au", "opt_status"):
        if k in d:
            out[k] = d[k]
    want = (n <= ctx.config.max_atoms_listed) if sites is None else bool(sites)
    if want:
        out["sites"] = [{"index": i, "symbol": s, "frac": [round(x, 6) for x in f], "cart": [round(x, 6) for x in c]}
                        for i, (s, f, c) in enumerate(zip(d["symbols"], d["frac"], d["cart"]))]
    elif n:
        out["sites_note"] = f"{n} sites not listed (pass sites: true)"
    return out


def _default_output(p: Path, tag: str, pbc) -> Path:
    ext = ".cif" if all(pbc) else ".xyz"
    return p.with_name(f"{p.stem}_{tag}{ext}")


def write_structure(ctx, target: Path, cell, frac, numbers, pbc, reason: str) -> Dict[str, Any]:
    low = target.name.lower()
    fmt = WRITE_FORMATS.get(target.suffix.lower())
    if low in ("poscar", "contcar") or low.startswith(("poscar", "contcar")):
        fmt = "vasp"
    if fmt is None:
        raise ValueError(f"{target.name}: write .cif, .xyz (extended XYZ), .vasp or POSCAR")
    if fmt in ("cif", "vasp") and not all(pbc):
        raise ValueError(f"a {'CIF' if fmt == 'cif' else 'POSCAR'} is a 3D cell; write this "
                         f"{sum(map(bool, pbc))}-periodic structure as .xyz (extended XYZ keeps the periodicity)")
    np = _np()
    from ase import Atoms
    import ase.io
    atoms = Atoms(numbers=[int(z) for z in numbers], cell=np.asarray(cell, float).reshape(3, 3),
                  scaled_positions=np.asarray(frac, float).reshape(-1, 3), pbc=[bool(x) for x in pbc])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if fmt == "cif":                    # ase's CIF writer writes bytes (as the GUI's cif_text)
            bbuf = io.BytesIO()
            ase.io.write(bbuf, atoms, format="cif")
            data = bbuf.getvalue()
        else:
            buf = io.StringIO()
            if fmt == "vasp":
                ase.io.write(buf, atoms, format="vasp", direct=True, sort=False)
            else:
                ase.io.write(buf, atoms, format=fmt)
            data = buf.getvalue().encode()
    return ctx.write_file(target, data, reason=reason)


def _arrays(d: Dict[str, Any]):
    return d["cell"], d["frac"], d["numbers"], tuple(bool(x) for x in d["pbc"])


def write_built(ctx, p: Path, built: Dict[str, Any], tag: str, output: Optional[str], reason: str) -> Dict[str, Any]:
    target = ctx.path(output, must_exist=False) if output else _default_output(p, tag, built["pbc"])
    if not ctx.inside(target) and not ctx.config.allow_outside_root:
        raise ValueError(f"{target} is outside the served folder")
    w = write_structure(ctx, target, built["cell"], built["frac"], built["numbers"], built["pbc"], reason)
    from mace.gui import structures as S
    from ase.geometry import cell_to_cellpar
    np = _np()
    cell = np.asarray(built["cell"], float).reshape(3, 3)
    numbers = [int(z) for z in built["numbers"]]
    par = [float(x) for x in cell_to_cellpar(cell)]
    lattice = dict(zip(("a", "b", "c", "alpha", "beta", "gamma"), par), volume=float(abs(np.linalg.det(cell))))
    sym = S.symmetry(cell, np.asarray(built["frac"], float), numbers, built["pbc"]) if len(numbers) <= 20000 else {}
    formula, z = S.reduced_formula(numbers)
    return {"written": w, "n_atoms": len(numbers), "reduced_formula": formula, "z": z, "lattice": lattice,
            "pbc": [bool(x) for x in built["pbc"]],
            "space_group": {k: sym.get(k) for k in ("number", "international")} if sym.get("available") else None,
            "summary": built.get("summary"), "info": {k: v for k, v in (built.get("info") or {}).items()
                                                      if k not in ("vectors", "terminations")}}


def _need_3d(d: Dict[str, Any], what: str) -> None:
    if not all(d.get("pbc") or ()):
        raise ValueError(f"{what} needs a 3D crystal; this structure is a {str(d.get('dimensionality')).lower()}")


# ---------------------------------------------------------------- handlers
def structure_inspect(ctx, args):
    p, d = read(ctx, args["path"], args.get("frame", -1), args.get("cif_setting"))
    symprec = args.get("symprec")
    if symprec is not None and abs(float(symprec) - 1e-3) > 1e-12:
        from mace.gui import structures as S
        np = _np()
        d["symmetry"] = S.symmetry(np.asarray(d["cell"], float), np.asarray(d["frac"], float),
                                   [int(z) for z in d["numbers"]], tuple(d["pbc"]), symprec=float(symprec))
    out = summary(d, ctx, p, args.get("sites"))
    vacuum = args.get("vacuum_threshold")
    if vacuum is not None:
        from mace.core.dimensionality import detect
        try:      # detect's own check of the value (mace calc --vacuum-threshold's)
            detect(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), [], [], float(vacuum))
        except ValueError as exc:
            raise ValueError(f"vacuum_threshold: {exc}")
    try:
        from mace.gui.structures import dimensionality_hint
        hint = dimensionality_hint(d["cell"], _np().asarray(d["cart"], float), tuple(d["pbc"]),
                                   None if vacuum is None else float(vacuum), numbers=d["numbers"])
        if hint:
            out["dimensionality_hint"] = hint
    except Exception:
        pass
    return out


def _matrix(raw) -> List[List[int]]:
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw):
        if any(float(x) != int(x) for x in raw):
            raise ValueError("matrix entries are integers")
        a, b, c = (int(x) for x in raw)
        return [[a, 0, 0], [0, b, 0], [0, 0, c]]
    if all(isinstance(r, (list, tuple)) and len(r) == 3 for r in raw):
        return [[int(x) for x in r] for r in raw]
    raise ValueError("matrix is [na, nb, nc] or a 3x3 list of integers")


def structure_supercell(ctx, args):
    p, d = read(ctx, args["path"], args.get("frame", -1), args.get("cif_setting"))
    m = _matrix(args["matrix"])
    from mace.gui import builders
    cell, frac, numbers, pbc = _arrays(d)
    built = builders.supercell(ctx=ctx, cell=cell, frac=frac, numbers=numbers, pbc=pbc, matrix=m)
    diag = all(m[i][j] == 0 for i in range(3) for j in range(3) if i != j)
    tag = ("x".join(str(m[i][i]) for i in range(3)) if diag else "supercell")
    return write_built(ctx, p, built, tag, args.get("output"), f"Supercell {tag} of {p.name} (mace mcp)")


def structure_standardize(ctx, args):
    p, d = read(ctx, args["path"], args.get("frame", -1), args.get("cif_setting"))
    kind = args["kind"]
    if kind != "setting" or tuple(bool(x) for x in d.get("pbc") or ()) != (True, True, False):
        _need_3d(d, "a standard cell")
    from mace.gui import builders
    cell, frac, numbers, pbc = _arrays(d)
    symprec = float(args.get("symprec") or 1e-3)
    if kind == "setting":
        built = builders.standardize(ctx=ctx, cell=cell, frac=frac, numbers=numbers, pbc=pbc, kind=kind,
                                     symprec=symprec, setting=args.get("standardize_setting") or "standard")
    elif kind == "symmetrize":
        built = builders.symmetrize(ctx=ctx, cell=cell, frac=frac, numbers=numbers, pbc=pbc, symprec=symprec)
    else:
        built = builders.standardize(ctx=ctx, cell=cell, frac=frac, numbers=numbers, pbc=pbc, kind=kind,
                                     symprec=symprec)
    return write_built(ctx, p, built, kind, args.get("output"), f"{kind.capitalize()} cell of {p.name} (mace mcp)")


def structure_slab(ctx, args):
    p, d = read(ctx, args["path"], args.get("frame", -1), args.get("cif_setting"))
    _need_3d(d, "a slab cut")
    from mace.gui import builders
    cell, frac, numbers, pbc = _arrays(d)
    hkl = [int(x) for x in args["hkl"]]
    if args.get("terminations_only"):
        t = builders.slab_terminations(cell, frac, numbers, builders.check_hkl(hkl))
        for row in t.get("terminations") or []:
            row.pop("thumb", None)
        return {"path": ctx.show(p), "hkl": hkl, **t}
    built = builders.slab(ctx=ctx, cell=cell, frac=frac, numbers=numbers, pbc=pbc, hkl=hkl,
                          layers=int(args.get("layers", 5)), vacuum=float(args.get("vacuum", 15.0)),
                          termination=int(args.get("termination", 0)), symmetric=bool(args.get("symmetric")))
    tag = "slab_" + "".join(str(x) for x in hkl).replace("-", "m")
    out = write_built(ctx, p, built, tag, args.get("output"), f"Slab {hkl} of {p.name} (mace mcp)")
    out["note"] = ("The slab is written as a 3D cell with vacuum along c; for a CRYSTAL SLAB calculation set it up "
                   "as a 2D system (dimensionality SLAB) in the deck options.")
    return out


def structure_clean(ctx, args):
    p = ctx.path(args["path"], kind="file")
    if p.suffix.lower() not in (".cif", ".d12"):
        raise ValueError(f"{p.name}: mace preopt reads .cif and .d12 files")
    from mace.preopt.core import method_kind
    method_kind(str(args.get("method") or "springs"))      # mace preopt's own refusal, before any replace preview
    outdir = ctx.path(args["output_dir"], must_exist=False) if args.get("output_dir") else p.parent
    if ctx.config.read_only:
        raise ValueError("the server runs with --read-only")
    outs = [outdir / f"{p.stem}_preopt.cif", outdir / f"{p.stem}_preopt.json"]
    existing = [o for o in outs if o.exists()]
    if existing:
        ctx.require_confirm("replace " + " and ".join(ctx.show(o) for o in existing),
                            {"existing": [ctx.show(o) for o in existing]})
        from mace.gui import history
        if history.root() is None:
            history.configure(ctx.root)
        history.snapshot(existing, "Replaced by mace mcp structure_clean", route="mcp")
    outdir.mkdir(parents=True, exist_ok=True)
    argv = ["preopt", str(p), "--method", str(args.get("method") or "springs"), "-o", str(outdir), "--json"]
    if args.get("relax_cell"):
        argv.append("--relax-cell")
    if args.get("keep_symmetry") is False:
        argv.append("--no-symmetry")
    for key, flag in (("symprec", "--symprec"), ("charge", "--charge"), ("uhf", "--uhf"), ("steps", "--steps"),
                      ("time_limit", "--time-limit"), ("threads", "--threads")):
        if args.get(key) is not None:
            argv += [flag, str(args[key])]
    if existing:
        argv.append("--force")
    limit = float(args.get("time_limit") or 600) + 300
    r = ctx.run_cli(argv, cwd=p.parent, timeout=limit)
    prov = None
    try:
        prov = json.loads(r["stdout"]) if r["stdout"].strip() else None
    except json.JSONDecodeError:
        prov = None
    if r["code"] != 0:
        raise ValueError(("mace preopt failed: " + (r["stderr"] or r["stdout"]).strip())[-4000:])
    return {"cif": ctx.show(outs[0]), "provenance_json": ctx.show(outs[1]), "provenance": prov,
            "log": (r["stderr"] or "")[-3000:], "argv": r["argv"],
            "next": "A starting geometry, not a result: set up a CRYSTAL OPT from the CIF (setup_d12_preview)."}


def mlip_models(ctx, args):
    r = ctx.run_cli(["mlip", "list", "--json"], timeout=120)
    if r["code"] != 0:
        raise ValueError((r["stderr"] or r["stdout"]).strip()[-2000:] or "mace mlip list failed")
    return json.loads(r["stdout"])
