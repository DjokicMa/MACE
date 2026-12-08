"""Golden item 11: the verdict of every dimensionality detector.

P4 unifies these (blueprint section 3.4); until then each one answers on its
own, and they disagree on slabs, molecules and properties runs. Each detector
is called the way its caller calls it and its verdict is recorded as returned
(int, string, bool, list or null), keyed by ``module.function``; a detector
that raises records ``{"raised": "<Type>: <first line>"}``, which is a result.

Case kinds (``case_id_from_path(rel, kind)``):

* ``out`` (corpus 707, suite 63): the CRYSTAL-text detectors on the output
  (callers: ``CrystalOutputParser.parse`` lines = content.split("\\n");
  ``d3_kpoints`` extract_lattice_parameters_from_output passes the block line
  of select_geometry_block(_geometry_blocks(lines), lines) to
  ``_final_dimensionality``; ``structures._out_dimensionality`` gets
  text.splitlines() as in read_out_frames; the rest get the file text or its
  path), the pbc/object detectors that read a path (``gui.batch.is_molecule``;
  ``Crystal23FreqParser.periodic_axes`` for FREQ outputs), and, as a second
  case kind ``outgeo``, the four geometric detectors on the final structure
  of ``mace.gui.structures.read_out`` as ``ase.Atoms(pbc=its pbc)`` (that pbc
  is its own ``dimensionality`` field). ``outgeo`` is split from ``out``
  because the geometric half needs ase and the text half does not.
* ``deck`` (corpus 401, suite 36): ``parse_d12_coordinates`` (its
  dimensionality branch), ``charge_records._geometry_atom_count`` (an atom
  count, recorded as returned), ``d12_calc_elastic.dimensionality_of`` with
  the deck's geometry keyword (line 2), ``kchoice.dimensionality_of`` (its
  caller's d12 fallback) and ``gui.batch.is_molecule``.
* ``cif`` (corpus 261, suite 6): ``ase.io.read``, then ``preopt.core
  .vacuum_axes``, ``calculators.tasks.periodicity``, ``gui.structures
  .dimensionality_hint(cell, cart, pbc)``, ``preopt.lowdim.dimensionality``,
  ``gui.clean.periodic_mask`` and ``gui.batch.is_molecule``.
* ``cube`` (suite 14): ``properties.volumetric.load(path).dimensionality``.
* ``molden`` (suite 6): ``orbitals.molden.read_molden(path).dimensionality``
  and ``orbitals.dataset.OrbitalRun.from_path(path).dimensionality()``.

Not recorded: ``properties/reference.py:154`` (needs an extraction dict; item 6
freezes those inputs) and the GUI request objects ``gui/volume.py:92``,
``gui/builders.py:104``, ``gui/server.py:2871``.

``agree.json`` per case: ``counts`` maps each detector whose verdict reads as a
number of periodic dimensions to it (ints as they are; CRYSTAL/SLAB/POLYMER/
HELIX/MOLECULE strings to 3/2/1/1/0; ``vacuum_axes`` and the pbc-less
``periodic_axes`` lists to 3 - len, resp. len; ``periodic_mask`` to the side of
its square block; a true ``is_slab_output`` to 2, a true ``is_molecule`` to 0;
a false boolean, an atom count and a null say nothing and are left out),
``distinct`` is the sorted set of those counts and ``agree`` whether it has at
most one member. The raw verdicts in ``verdicts.json`` are never dropped.

Sources: the corpus under test/ (read in place, read-only) and the example
suite (``.xz`` files decompressed with lzma into the case folder).
"""
import json
import lzma
import os
import shutil
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path

ITEM = 11
TITLE = "every dimensionality detector's verdict (outputs, decks, CIFs, cubes, Molden files)"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 300
CORPUS = True

REQUIRES = {"out": (), "outgeo": ("ase",), "deck": (), "cif": ("ase",), "cube": ("numpy",), "molden": ("numpy",)}
SUFFIX = {"out": ".out", "outgeo": ".out", "deck": ".d12", "cif": ".cif", "cube": ".cube", "molden": ".molden"}
_DIM_WORDS = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "HELIX": 1, "MOLECULE": 0}


def _suite_items(repo):
    """(rel, kind, src) for every suite file this item reads."""
    suite = repo / "examples" / "suite"
    out = []
    # a recipe section (the Builder's examples) is not walked: tests/test_bld_recipes_e2e.py rebuilds it (PB-T1)
    skip = tuple(s["folder"] + "/" for s in json.loads((suite / "MANIFEST.json").read_text(encoding="utf-8"))
                 .get("sections", {}).values() if s.get("kind") == "recipes")
    for p in sorted(suite.rglob("*")):
        if not p.is_file() or p.relative_to(suite).as_posix().startswith(skip):
            continue
        name = p.name[:-3] if p.name.endswith(".xz") else p.name
        rel = "suite/" + str(p.relative_to(suite))
        rel = rel[:-3] if rel.endswith(".xz") else rel
        low = name.lower()
        src = str(p.relative_to(repo))
        if low.endswith(".out"):
            out += [(rel, "out", src), (rel, "outgeo", src)]
        elif low.endswith(".d12"):
            out.append((rel, "deck", src))
        elif low.endswith(".cif"):
            out.append((rel, "cif", src))
        elif low.endswith(".cube"):
            out.append((rel, "cube", src))
        elif low.endswith(".molden"):
            out.append((rel, "molden", src))
    return out


def cases(ctx):
    found = []
    if ctx.corpus is not None:
        for p in sorted(ctx.corpus.rglob("*")):
            if not p.is_file():
                continue
            low = p.name.lower()
            rel = str(p.relative_to(ctx.corpus))
            if low.endswith(".out"):
                found += [(rel, "out", rel), (rel, "outgeo", rel)]
            elif low.endswith(".d12"):
                found.append((rel, "deck", rel))
            elif low.endswith(".cif"):
                found.append((rel, "cif", rel))
    out = [Case(case_id_from_path(rel, kind), "corpus", {"src": src, "kind": kind, "rel": rel}, REQUIRES[kind])
           for rel, kind, src in found]
    out += [Case(case_id_from_path(rel, kind), "repo", {"src": src, "kind": kind, "rel": rel}, REQUIRES[kind])
            for rel, kind, src in _suite_items(ctx.repo)]
    return out


# ------------------------------------------------------------------ helpers
def _plain(x):
    """JSON-able: numpy to Python, tuples and sets to lists, Path to str."""
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(_plain(v) for v in x)
    if isinstance(x, Path):
        return str(x)
    return x


def _call(fn, *args):
    try:
        return _plain(fn(*args))
    except (Exception, SystemExit) as exc:      # a raise is a verdict
        first = (str(exc).splitlines() or [""])[0]
        return {"raised": "%s: %s" % (type(exc).__name__, first)}


def _count(name, v):
    """The number of periodic dimensions a verdict reads as, or None."""
    if isinstance(v, dict) and "raised" in v:
        return None
    short = ".".join(name.split(".")[-2:])
    if short == "d3_kpoints.is_slab_output":
        return 2 if v is True else None
    if short in ("batch.is_molecule", "imaginary_modes.is_molecule"):
        return 0 if v is True else None
    if short == "core.vacuum_axes":
        return 3 - len(v)
    if short in ("CrystalPropertyExtractor.periodic_axes", "Crystal23FreqParser.periodic_axes"):
        return len(v)
    if short == "clean.periodic_mask":
        return None if v is None else int(round(sum(sum(r) for r in v) ** 0.5))
    if short == "structures.dimensionality_hint":
        return _DIM_WORDS.get(v.get("dim"))
    if short == "charge_records._geometry_atom_count" or short.startswith("structures.read_out") or short == "io.read":
        return None
    if short in ("d3_kpoints._final_dimensionality", "d3_bz.structure_of", "d12_calc_elastic.dimensionality_of"):
        v = v.get("dim") if isinstance(v, dict) else v
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        return _DIM_WORDS.get(v.upper())
    return None


def _agree(verdicts):
    counts = {}
    for k, v in verdicts.items():
        n = _count(k, v)
        if n is not None:
            counts[k] = n
    distinct = sorted(set(counts.values()))
    return {"counts": counts, "distinct": distinct, "agree": len(distinct) <= 1}


def _stage(case, ctx):
    """The input as a plain file in the work folder (suite .xz decompressed;
    corpus files are read in place)."""
    src = case.params["src"]
    if case.source == "corpus":
        return ctx.corpus / src
    srcpath = ctx.repo / src
    if not srcpath.name.endswith(".xz"):
        return srcpath
    dest = ctx.workdir / "s" / Path(srcpath.name[:-3]).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(srcpath, "rb") as fin, open(dest, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    return dest


def _geometry(atoms, v):
    from mace.preopt.core import vacuum_axes
    from mace.calculators.tasks import periodicity
    from mace.preopt.lowdim import dimensionality
    from mace.gui.structures import dimensionality_hint
    from mace.gui.clean import periodic_mask
    v["mace.preopt.core.vacuum_axes"] = _call(vacuum_axes, atoms)
    v["mace.calculators.tasks.periodicity"] = _call(periodicity, atoms)
    v["mace.gui.structures.dimensionality_hint"] = _call(
        lambda *a: dimensionality_hint(*a, numbers=atoms.numbers), atoms.cell.array, atoms.positions,
        tuple(bool(p) for p in atoms.pbc))
    v["mace.preopt.lowdim.dimensionality"] = _call(dimensionality, atoms)
    v["mace.gui.clean.periodic_mask"] = _call(periodic_mask, atoms)


def _batch_is_molecule(path):
    from mace.gui.batch import is_molecule
    return is_molecule(Path(path))


# ------------------------------------------------------------------ produce
def _out_text(path, rel):
    v = {}
    text = Path(path).read_text(errors="replace")
    lines_split = text.split("\n")

    def parser_dim():
        from mace.codes.crystal.d12.d12_parsers import CrystalOutputParser
        p = CrystalOutputParser(str(path))
        p._extract_dimensionality(lines_split)
        return p.data["dimensionality"]

    def final_dim():
        from mace.codes.crystal.d3 import d3_kpoints as K
        if K._geometry_blocks is None:
            return {"no_blocks": "seekpath_interface unavailable"}
        block, which = K.select_geometry_block(K._geometry_blocks(lines_split), lines_split)
        if block is None:
            return {"block_line": None, "which": which, "dim": None}
        return {"block_line": block["line"], "which": which,
                "dim": K._final_dimensionality(lines_split, block["line"])}

    def bz_dim():
        from mace.codes.crystal.d3 import d3_bz
        st = d3_bz.structure_of(str(path))
        return None if st is None else {"dim": st["dim"]}

    def kpath():
        from mace.gui.setup import _kpath_dimensionality
        return _kpath_dimensionality(path)

    def prop(name):
        def run():
            from mace.utils.property_extractor import CrystalPropertyExtractor as C
            return getattr(C, name)(text)
        return run

    def mod(modname, fn, arg):
        def run():
            import importlib
            return getattr(importlib.import_module(modname), fn)(arg)
        return run

    from mace.codes.crystal.d3 import d3_kpoints  # noqa: F401  (a failed import is recorded by each call below)
    v["Crystal_d12.d12_parsers.CrystalOutputParser._extract_dimensionality"] = _call(parser_dim)
    v["Crystal_d3.d3_kpoints.output_dimensionality"] = _call(mod("d3_kpoints", "output_dimensionality", str(path)))
    v["Crystal_d3.d3_kpoints.is_slab_output"] = _call(mod("d3_kpoints", "is_slab_output", str(path)))
    v["Crystal_d3.d3_kpoints._final_dimensionality"] = _call(final_dim)
    v["mace.phonopy_bridge.parent.output_dimensionality"] = _call(
        mod("mace.phonopy_bridge.parent", "output_dimensionality", text))
    v["mace.utils.property_extractor.CrystalPropertyExtractor._dimensionality"] = _call(prop("_dimensionality"))
    v["mace.utils.property_extractor.CrystalPropertyExtractor.periodic_axes"] = _call(prop("periodic_axes"))
    v["Crystal_d3.d3_bz.structure_of"] = _call(bz_dim)
    v["mace.utils.formula_extractor.output_dimensionality"] = _call(
        mod("mace.utils.formula_extractor", "output_dimensionality", str(path)))
    v["mace.utils.imaginary_modes.is_molecule"] = _call(mod("mace.utils.imaginary_modes", "is_molecule", text))
    v["mace.elastic.analysis.dimensionality"] = _call(mod("mace.elastic.analysis", "dimensionality", text))
    v["mace.orbitals.kchoice.dimensionality_of"] = _call(mod("mace.orbitals.kchoice", "dimensionality_of", text))
    v["mace.gui.structures._out_dimensionality"] = _call(
        mod("mace.gui.structures", "_out_dimensionality", text.splitlines()))
    v["mace.gui.setup._kpath_dimensionality"] = _call(kpath)
    v["mace.gui.batch.is_molecule"] = _call(_batch_is_molecule, path)
    if rel.startswith("FREQ/") or "/FREQ/" in rel:
        def vib():
            from mace.plotting.engines.vibmode_viewer import Crystal23FreqParser
            return Crystal23FreqParser(str(path)).periodic_axes()
        v["mace.plotting.engines.vibmode_viewer.Crystal23FreqParser.periodic_axes"] = _call(vib)
    return v


def _out_geo(path):
    v = {}
    import ase

    try:
        from mace.gui.structures import read_out
        data = read_out(Path(path))
    except Exception as exc:
        first = (str(exc).splitlines() or [""])[0]
        v["mace.gui.structures.read_out"] = {"raised": "%s: %s" % (type(exc).__name__, first)}
        return v
    v["mace.gui.structures.read_out"] = {"dimensionality": data["dimensionality"], "pbc": data["pbc"],
                                         "n_atoms": len(data["numbers"])}
    atoms = ase.Atoms(numbers=data["numbers"], positions=data["cart"], cell=data["cell"], pbc=data["pbc"])
    _geometry(atoms, v)
    return v


def _deck(path):
    v = {}
    text = Path(path).read_text(errors="replace")
    lines = text.splitlines()

    def coords():
        from mace.codes.crystal.d12.check_geometry_mismatch import parse_d12_coordinates
        return parse_d12_coordinates(str(path))["dimensionality"]

    def atoms():
        from mace.codes.crystal.d12.charge_records import _geometry_atom_count
        return _geometry_atom_count(lines)

    def elastic():
        from mace.codes.crystal.d12.d12_calc_elastic import dimensionality_of
        keyword = lines[1].strip() if len(lines) > 1 else None
        return {"keyword": keyword, "dim": dimensionality_of(keyword)}

    def kchoice():
        from mace.orbitals.kchoice import dimensionality_of
        return dimensionality_of(text)

    v["Crystal_d12.check_geometry_mismatch.parse_d12_coordinates"] = _call(coords)
    v["Crystal_d12.charge_records._geometry_atom_count"] = _call(atoms)
    v["Crystal_d12.d12_calc_elastic.dimensionality_of"] = _call(elastic)
    v["mace.orbitals.kchoice.dimensionality_of"] = _call(kchoice)
    v["mace.gui.batch.is_molecule"] = _call(_batch_is_molecule, path)
    return v


def _cif(path):
    v = {}
    try:
        from ase.io import read
        atoms = read(str(path))
    except Exception as exc:
        first = (str(exc).splitlines() or [""])[0]
        v["ase.io.read"] = {"raised": "%s: %s" % (type(exc).__name__, first)}
        v["mace.gui.batch.is_molecule"] = _call(_batch_is_molecule, path)
        return v
    v["ase.io.read"] = {"n_atoms": len(atoms), "pbc": [bool(p) for p in atoms.pbc]}
    _geometry(atoms, v)
    v["mace.gui.batch.is_molecule"] = _call(_batch_is_molecule, path)
    return v


def _cube(path):
    def run():
        from mace.properties import volumetric
        return volumetric.load(path).dimensionality
    return {"mace.properties.volumetric.Grid.dimensionality": _call(run)}


def _molden(path):
    def a():
        from mace.orbitals.molden import read_molden
        return read_molden(path).dimensionality

    def b():
        from mace.orbitals.dataset import OrbitalRun
        return OrbitalRun.from_path(path).dimensionality()
    return {"mace.orbitals.molden.MoldenData.dimensionality": _call(a),
            "mace.orbitals.dataset.OrbitalRun.dimensionality": _call(b)}


def produce(case, ctx):
    kind = case.params["kind"]
    path = _stage(case, ctx)
    rel = case.params["rel"]
    if kind == "out":
        v = _out_text(path, rel)
    elif kind == "outgeo":
        v = _out_geo(path)
    elif kind == "deck":
        v = _deck(path)
    elif kind == "cif":
        v = _cif(path)
    elif kind == "cube":
        v = _cube(path)
    else:
        v = _molden(path)
    return {"verdicts.json": v, "agree.json": _agree(v)}
