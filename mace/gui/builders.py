"""The GUI's cell builders, now in the code-neutral Builder: ``mace/builder/cell.py`` (decision 47).

This module keeps ``file_details`` (the Files pane's pool job) and re-exports every other name of
``mace.builder.cell`` through a module ``__getattr__``, which imports it on first use: so ``import
mace.gui.builders`` (``mace gui`` startup, ``server.py``'s module-level import) loads no ``mace.builder``
module (BUILDER BK1), while ``mace.gui.builders.supercell is mace.builder.cell.supercell`` (BK12, BK96)
and the pool's ``getattr(builders, name)`` keep working. Every use reads ``mace.builder.cell`` again, so
a test patches the functions there: ``monkeypatch.setattr`` on this module would not reach the moved
code's own calls.
"""
from __future__ import annotations

from pathlib import Path

#: dir() of mace.gui.builders at the W16 base (33c60392), less file_details and dunders: the names
#: this shim lists (``__dir__``); ``__getattr__`` forwards any name ``mace.builder.cell`` has
FORWARDED = (
    "Any", "Dict", "GRID_STEP", "INTERSTITIAL_MAX", "MAX_ENTRY", "MERGE", "MIN_EMPTY", "NOCTX", "Optional",
    "PLANE_TOL", "Path", "SWEEP", "_NoCtx", "_bulk", "_dataset", "_formula", "_group", "_nearest_distance",
    "_plane_info", "_plane_name", "_planes", "_shortest", "_surface_cells", "_wyckoff_of", "annotations",
    "check_hkl", "check_matrix", "check_periodic", "check_supercell", "clean_job", "defect_info", "defect_sites",
    "defect_supercell", "identity", "interstitial_candidates", "itertools", "lattice_points", "make_defect",
    "nonperiodic_repeats", "np", "result", "slab", "slab_terminations", "standardize", "supercell", "symmetrize",
    "symmetrize_sweep", "symmetry_of", "time")


def __getattr__(name: str):
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    cell = importlib.import_module("mace.builder.cell")
    try:
        return getattr(cell, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__():
    return sorted(set(globals()) | set(FORWARDED))


# ---------------------------------------------------------------- file details (plan T11)
def _code_of(path: Path):
    """{"code": <name>} of a registered code other than the default that claims ``path`` as its output (by its
    head) or its input (by content), else {} (the default code's files, and a log no code claims)."""
    from mace import codes
    default = codes.code_or_default(None)
    try:
        found = codes.for_output(path)
        if found.name == default:
            found = codes.for_input(path)
    except Exception:  # boundary: an unavailable code claims nothing; the details stay as they were
        return {}
    return {"code": found.name} if found is not None and found.name != default else {}


def file_details(ctx=None, paths=(), **_):
    """The explorer's secondary text for structure files, read in a pool
    worker: {path: {formula, n, sg, kind}} or {path: {error}}. A CRYSTAL
    output gives its last frame, through the byte-offset index; a Quantum
    ESPRESSO or LAMMPS file (.pwi, .pwo, .lmp, .lammpstrj) its structure
    through the code's own reader, as it opens. A file another code claims
    (a LAMMPS log, a .pwo) also names that ``code`` (``codes.for_output``):
    Setup tells a LAMMPS log from a CRYSTAL .log by it. The details show a
    space group only, so a chain's rod group and a molecule's point group
    are not searched for here (U-434: half of a cold listing's time)."""
    from mace.utils import lowdim_groups
    with lowdim_groups.search_skipped():
        return _file_details(ctx, paths)


def _file_details(ctx, paths):
    from . import filekind, outindex, structures as S
    out = {}
    paths = list(paths)
    for k, p in enumerate(paths):
        if ctx is not None:
            ctx.check()
            ctx.progress((k + 1) / max(1, len(paths)), f"{k + 1} of {len(paths)} files")
        try:
            path = Path(p)
            if filekind.is_refinable(path.name):
                # what the file is, by content (plan E1): a job log or a properties output has no geometry
                info = filekind.refine(path)
                if info["role"] != "crystal_out":
                    out[p] = {**info, "kind": info["role"], **_code_of(path)}
                    continue
                idx = outindex.build(path)
                if not idx.n_steps:
                    out[p] = {**info, "kind": "freq" if idx.freq else "out", "nogeom": True}
                    continue
                if idx.dim == 0:
                    info["dim"] = 0
                data = idx.payload(-1, {"kind": "out", "path": str(path)})
                sym = data.get("symmetry") or {}
                out[p] = {"formula": data.get("reduced_formula") or data.get("formula"), "n": len(data["numbers"]),
                          "sg": sym.get("international") if sym.get("available") else None,
                          "sg_number": sym.get("number") if sym.get("available") else None,
                          "kind": "freq" if idx.freq else "out", **info}
                continue
            else:
                data = S.read_structure(path)
                kind = path.suffix.lower().lstrip(".")
            sym = data.get("symmetry") or {}
            out[p] = {"formula": data.get("reduced_formula") or data.get("formula"), "n": len(data["numbers"]),
                      "sg": sym.get("international") if sym.get("available") else None,
                      "sg_number": sym.get("number") if sym.get("available") else None, "kind": kind,
                      **(_code_of(path) if kind in ("pwo", "pwi", "lmp", "lammpstrj") else {}),
                      # a dump's frame too large for its symmetry to be computed here: the listing says so
                      **({"sym_note": sym.get("note")} if kind == "lammpstrj" and sym.get("not_computed") else {})}
        except Exception as exc:          # one bad file never spoils the batch
            out[p] = {"error": (str(exc).splitlines() or [type(exc).__name__])[0][:200]}
    return out
