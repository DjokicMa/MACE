"""Golden item 12: every k-point function, the transport mesh and the Fermi level.

What each function gives, grouped by the rule that owns it (blueprint 3.3;
core/kmesh re-implements rule A from this):

  A  real-space window   generate_k_points, symmetric_k_points, slab_k_points,
                         k_mesh_text, describe_k_mesh          (rule_a@grid, repo)
  B  inherit the SHRINK  extract_shrink_from_out, parent_newk_is,
                         extract_and_process_shrink, D3Generator._newk_mesh,
                         get_recommended_doss_shrink, set_k_mesh,
                         planner._ask_step_kpoints             (scf outputs; rule_b@grid)
  C  reciprocal spacing  reciprocal_lengths, transport_k_spacing,
                         transport_standard_is, transport_mesh (scf outputs);
                         run_mesh, band_lorenz, run_out, mesh_note (TRANSPORT outputs)
  D  real-space density  dftb._kpts                            (every CIF)
  readers                gui/setup._shrink_of, resources_suggest._shrink,
                         settings_extractor.extract_input_settings (its shrink_factor),
                         DummyFileCreator._extract_shrink, defects host_shrink,
                         soc_ecp._monkhorst_equals_gilat, extract_shrink_from_d12 (decks;
                         host_shrink also on the whole deck, as classify_host refuses most);
                         orbitals choose_kmesh (scf outputs); parent.scaled_mesh and
                         seekpath calculate_minimum_shrink (readers@grid)
  Fermi level            run_fermi (BAND and DOSS outputs), scf_fermi (scf outputs)

Kinds: scf (corpus OPT and SP *.out, suite OPT/SP outputs), prop (BAND, DOSS and
TRANSPORT outputs), deck (.d12), cif. Corpus cases read test/ in place; suite
files are decompressed with their same-stem siblings into workdir/s/ (several
functions read the .d12, .f25 or .DAT beside an output).

Not called (reached through a listed caller): _newk_from_shrink_lines (through
extract_shrink_from_out and extract_shrink_from_d12), and
transport_mesh.cached_note/add_note (they keep a cache: a write into the corpus).
Called through a driver: D3Generator._newk_mesh (the generator is built as
main() builds it, D3Generator(out, "DOSS")); planner._ask_step_kpoints (object.__new__
(WorkflowPlanner), builtins.input answering from a list); set_k_mesh (an options
dict before and after). A function that raises records {"raised": "Type: first line"}.
Floats keep Python's repr; the reciprocal lengths and band_lorenz go through
f"{x:.10g}" (they come from a matrix inverse and a median, which differ in the last
digits between MKL numpy 1.26 and OpenBLAS numpy 2.x).
"""
import builtins
import contextlib
import dataclasses
import io
import itertools
import json
import lzma
import os
import re
import shutil
import sys
import types
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path

ITEM = 12
TITLE = "every k-point function, transport_mesh and fermi_level"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 300
CORPUS = True

SCF_DIRS = ("OPT", "SP")
PROP_DIRS = ("BAND", "DOSS", "TRANSPORT")
DIMS = ("CRYSTAL", "SLAB", "POLYMER", "MOLECULE")
SPACEGROUPS = (1, 2, 12, 16, 63, 75, 139, 166, 191, 194, 225, 227, 229)
LENGTHS_ISO = tuple(list(range(1, 61)) + list(range(65, 121, 5)))
LENGTHS_ANISO = (2.5, 4.2, 7.3, 15.0, 25.0, 39.9, 40.0, 120.0)
MESH_TRIPLES = ((1, 1, 1), (4, 4, 4), (8, 12, 16), (12, 8, 4), (6, 6, 3), (10, 6, 6),
                (16, 16, 1), (5, 7, 9))
CELLS = (None, [3.0, 5.0], [2.46, 2.46], [10.0, 3.0])
K_TEXT_VALUES = (0, 1, 8, -1, True, False, None, "", "auto", " AUTO ", "8 16", "8 8 4", "1 2 3 4",
                 "x", "8.5", 8.0, [8, 16], (4, 4, 4), [1, 2, 3, 4], ["a"], "0 8", "  12  ")
TRANSPORT_CONFIGS = (
    {"k_resolution": "screening"}, {"k_resolution": "standard"}, {"k_resolution": "fine"},
    {"k_resolution": "spacing", "k_spacing": 0.05}, {"k_resolution": "spacing"},
    {"k_resolution": "is", "newk_is": 20}, {"k_resolution": "is", "newk_is": 2},
    {"k_resolution": "is"}, {}, None,
)
POINT_SETS = {
    "fcc": {"G": [0, 0, 0], "X": [0.5, 0, 0.5], "L": [0.5, 0.5, 0.5], "W": [0.5, 0.25, 0.75],
            "K": [0.375, 0.375, 0.75]},
    "hex": {"G": [0, 0, 0], "M": [0.5, 0, 0], "K": [1 / 3, 1 / 3, 0], "A": [0, 0, 0.5]},
    "hex_short": {"K": [0.3333333, 0.6666666, 0.0]},
    "decimals": {"a": [0.1, 0.2, 0.3], "b": [0.7, 0.9, 0.0]},
    "rhomb": {"eta": [0.2928932188, 0.7071067812, 0.5], "nu": [0.6, 0.4, 0.5]},
    "noise": {"p": [0.37500000001, 1e-12, 0.25]},
    "odd": {"p": [1 / 7, 2 / 7, 3 / 7]},
    "empty": {},
    "gamma": {"G": [0.0, 0.0, 0.0]},
    "negative": {"p": [-0.5, 0.25, -0.125]},
}
READERS_OLD = ((8, 8, 8), (12, 12, 6), (10, 10, 10), (16, 8, 4), (7, 7, 7), (1, 1, 1), (24, 24, 1))
READERS_ISP = (8, 16, 24, 48)
READERS_DIAG = ((1, 1, 1), (2, 2, 2), (3, 3, 1), (2, 2, 1), (4, 4, 4), (3, 3, 3), (5, 1, 1), (2, 3, 4))
STEP_ANSWERS = ([""], ["8 16"], ["8 8 4"], ["auto"], ["x", "8"])
SET_MESHES = ("8 16", "8 8 4", "auto", "12 12 12")
SET_OPTIONS = ({}, {"k_points": "4 8", "k_points_set": False}, {"k_points": None, "k_points_set": True})
GRID_CASES = ("rule_a@grid", "rule_b@grid", "readers@grid")


def _suite_name(p, suite):
    rel = "suite/" + str(p.relative_to(suite))
    return rel[:-3] if rel.endswith(".xz") else rel


def _prop_requires(sub):
    # the transport plot code prints "ASE not available" (into the captured stdout of
    # band_lorenz) without ase: that run is another representation, so it needs ase
    return ("ase",) if sub == "TRANSPORT" else ()


def cases(ctx):
    out = []
    for g in GRID_CASES:
        rule, _, tail = g.partition("@")
        out.append(Case(case_id_from_path(rule, tail), "repo", {"grid": rule}))
    suite = ctx.repo / "examples" / "suite"
    # suite: outputs (scf = OPT/SP, prop = BAND/DOSS/TRANSPORT), decks, CIFs
    for p in sorted(suite.glob("*/*/*/*.out.xz")):
        dirname = p.parent.name
        kind = "scf" if dirname in SCF_DIRS else "prop" if dirname in PROP_DIRS else None
        if kind:
            out.append(Case(case_id_from_path(_suite_name(p, suite), kind), "repo",
                            {"src": str(p.relative_to(ctx.repo)), "kind": kind},
                            _prop_requires(dirname)))
    for p in sorted(suite.rglob("*.d12")):
        out.append(Case(case_id_from_path(_suite_name(p, suite), "deck"), "repo",
                        {"src": str(p.relative_to(ctx.repo)), "kind": "deck"}))
    # a recipe section (the Builder's examples) is not walked: tests/test_bld_recipes_e2e.py rebuilds it (PB-T1)
    skip = tuple(s["folder"] + "/" for s in json.loads((suite / "MANIFEST.json").read_text(encoding="utf-8"))
                 .get("sections", {}).values() if s.get("kind") == "recipes")
    for p in (p for p in sorted(suite.rglob("*.cif")) if not p.relative_to(suite).as_posix().startswith(skip)):
        out.append(Case(case_id_from_path(_suite_name(p, suite), "cif"), "repo",
                        {"src": str(p.relative_to(ctx.repo)), "kind": "cif"}, ("ase",)))
    if ctx.corpus is not None:
        for sub in SCF_DIRS + PROP_DIRS:
            kind = "scf" if sub in SCF_DIRS else "prop"
            for p in sorted((ctx.corpus / sub).glob("*.out")):
                rel = "%s/%s" % (sub, p.name)
                out.append(Case(case_id_from_path(rel, kind), "corpus", {"src": rel, "kind": kind},
                                _prop_requires(sub)))
        for kind, pattern in (("deck", "*.d12"), ("cif", "*.cif")):
            for p in sorted(ctx.corpus.rglob(pattern)):
                rel = p.relative_to(ctx.corpus)
                if rel.parts[0].startswith("_"):
                    continue
                out.append(Case(case_id_from_path(rel.as_posix(), kind), "corpus",
                                {"src": rel.as_posix(), "kind": kind},
                                ("ase",) if kind == "cif" else ()))
    return out


# ------------------------------------------------------------------ helpers

def _plain(x):
    """JSON-able, deterministic."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _plain(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((_plain(v) for v in x), key=repr)
    if isinstance(x, Path):
        return str(x)
    if hasattr(x, "tolist"):
        return _plain(x.tolist())
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        return _plain(x.item())
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return repr(x)


def _g10(x):
    return None if x is None else "%.10g" % float(x)


def _first_line(exc):
    msg = str(exc).strip().splitlines()
    return "%s: %s" % (type(exc).__name__, msg[0] if msg else "")


def _call(fn, *args, **kwargs):
    """{"result": ..., "stdout": ...} or {"raised": "Type: first line"}; stdout/stderr only if any."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            res = fn(*args, **kwargs)
        entry = {"result": _plain(res)}
    except Exception as exc:
        entry = {"raised": _first_line(exc)}
    if buf.getvalue():
        entry["stdout"] = buf.getvalue()
    return entry


def _fermi(fl):
    return {"value_au": fl.value_au, "file_au": fl.file_au, "derived": fl.derived, "note": fl.note,
            "shift_au": fl.shift_au, "known": fl.known}


def _d12_constants():
    try:
        from mace.codes.crystal.d12 import d12_constants
    except ImportError:
        from Crystal_d12 import d12_constants
    return d12_constants


def _d3_module(name):
    try:
        return __import__("mace.codes.crystal.d3." + name, fromlist=[name])
    except ImportError:
        return __import__(name)


def _stage(case, ctx):
    """The source file on disk (corpus: in place; suite: decompressed with its siblings in workdir/s)."""
    if case.source == "corpus":
        return ctx.corpus / case.params["src"]
    src = ctx.repo / case.params["src"]
    dest = ctx.workdir / "s"
    dest.mkdir(exist_ok=True)
    name = src.name[:-3] if src.name.endswith(".xz") else src.name
    stem = name.split(".")[0]
    if case.params["kind"] in ("scf", "prop"):
        for sib in sorted(src.parent.iterdir()):
            if sib.is_file() and sib.name.split(".")[0] == stem:
                target = dest / (sib.name[:-3] if sib.name.endswith(".xz") else sib.name)
                if sib.name.endswith(".xz"):
                    with lzma.open(sib, "rb") as fin, open(target, "wb") as fout:
                        shutil.copyfileobj(fin, fout)
                else:
                    shutil.copyfile(sib, target)
    else:
        shutil.copyfile(src, dest / name)
    return dest / name


# ------------------------------------------------------------------ the grids

def _rule_a():
    C = _d12_constants()
    gen = []
    for dim in DIMS:
        for sg in SPACEGROUPS:
            for a in LENGTHS_ISO:
                gen.append([dim, sg, a, a, a, list(C.generate_k_points(a, a, a, dim, sg))])
            for a, b, c in itertools.product(LENGTHS_ANISO, repeat=3):
                gen.append([dim, sg, a, b, c, list(C.generate_k_points(a, b, c, dim, sg))])
    sym = []
    for k in MESH_TRIPLES:
        for sg in list(range(1, 231)) + [0, 231, None, "x", "63", True, 12.0]:
            sym.append(["CRYSTAL", k, sg, _call(C.symmetric_k_points, k, "CRYSTAL", sg)])
        for g in list(range(1, 81)) + [0, 81, None, "x", True]:
            sym.append(["SLAB", k, g, _call(C.symmetric_k_points, k, "SLAB", g)])
        for dim in ("POLYMER", "MOLECULE"):
            for g in (None, 1, 5, 50, "x"):
                sym.append([dim, k, g, _call(C.symmetric_k_points, k, dim, g)])
    slab = []
    for k in MESH_TRIPLES:
        for g in list(range(0, 83)) + [None, "x", True, "47", 47.0]:
            for cell in CELLS:
                slab.append([k, g, cell, _call(C.slab_k_points, k, g, cell)])
    rows = {"layer_group_rows": [list(r[:2]) for r in C.LAYER_GROUP_ROWS],
            "centered_rectangular": sorted(C.CENTRED_RECTANGULAR_LAYER_GROUPS)}
    texts = [[repr(v), C.k_mesh_text(v)] for v in K_TEXT_VALUES]
    desc = [[m, _call(C.describe_k_mesh, m)]
            for m in ("auto", "8 16", "8 8 4", "1 1 1", "12", "", "x y z w")]
    return {"rule_a_generate.json": gen, "rule_a_symmetric.json": sym, "rule_a_slab.json": slab,
            "rule_a_text.json": {"mesh_text": texts, "describe": desc, "tables": rows}}


def _planner():
    from mace.workflow.planner import WorkflowPlanner
    return WorkflowPlanner, object.__new__(WorkflowPlanner)


def _ask_kpoints(answers):
    cls, planner = _planner()
    it = iter(answers)
    seen = []

    def fake_input(prompt=""):
        seen.append(prompt)
        try:
            return next(it)
        except StopIteration:
            raise EOFError("no more scripted answers")
    cfg = {}
    real = builtins.input
    buf = io.StringIO()
    builtins.input = fake_input
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            planner._ask_step_kpoints(cfg)
        entry = {"config": cfg}
    except BaseException as exc:
        entry = {"config": cfg, "raised": _first_line(exc)}
    finally:
        builtins.input = real
    entry["prompts"] = seen
    entry["text"] = buf.getvalue()
    return entry


def _rule_b():
    D3I = _d3_module("d3_interactive")
    try:
        from mace.codes.crystal.d12 import CRYSTALOptToD12 as O12
    except ImportError:
        from Crystal_d12 import CRYSTALOptToD12 as O12
    doss = []
    for dim in range(0, 4):
        for is_ in range(1, 49):
            for warn in (True, False):
                doss.append([dim, is_, warn, _call(D3I.get_recommended_doss_shrink, dim, is_, warn_only=warn)])
    setk = []
    for mesh in SET_MESHES:
        for opts in SET_OPTIONS:
            options = dict(opts)
            entry = _call(O12.set_k_mesh, options, mesh, "golden")
            setk.append([mesh, opts, options, entry])
    ask = [[answers, _ask_kpoints(answers)] for answers in STEP_ANSWERS]
    return {"rule_b_doss_shrink.json": doss, "rule_b_set_k_mesh.json": setk,
            "rule_b_ask_step_kpoints.json": ask}


def _readers_grid():
    from mace.phonopy_bridge.parent import scaled_mesh
    SI = _d3_module("seekpath_interface")
    scaled = []
    for old in READERS_OLD:
        for isp in READERS_ISP:
            for diag in READERS_DIAG:
                scaled.append([list(old), isp, list(diag), _call(scaled_mesh, old, isp, diag)])
    mins = []
    for name in sorted(POINT_SETS):
        for md in (None, 1000, 100):
            if md is None:
                mins.append([name, None, _call(SI.calculate_minimum_shrink, POINT_SETS[name])])
            else:
                mins.append([name, md, _call(SI.calculate_minimum_shrink, POINT_SETS[name], md)])
    return {"readers_scaled_mesh.json": scaled, "readers_minimum_shrink.json": mins}


# ------------------------------------------------------------------ per kind

def _printed_fermi(text):
    hits = re.findall(r"FERMI ENERGY\s+([-\d.E+\-]+)", text, re.I)
    return float(hits[-1]) if hits else None


def _scf(out):
    D3I = _d3_module("d3_interactive")
    D3K = _d3_module("d3_kpoints")
    C = _d3_module("d3_config")
    res = {}
    for doss in (False, True):
        for dim in (None, 0, 1, 2, 3):
            res["extract_shrink_from_out[for_doss=%s,dim=%s]" % (doss, dim)] = _call(
                D3I.extract_shrink_from_out, str(out), for_doss=doss, dimensionality=dim)
    res["parent_newk_is"] = _call(D3I.parent_newk_is, str(out))
    base = out.stem.split("_")[0]
    res["extract_and_process_shrink[config={}]"] = _call(
        D3K.extract_and_process_shrink, str(out), base, out.parent, {})
    res["extract_and_process_shrink[config=auto]"] = _call(
        D3K.extract_and_process_shrink, str(out), out.stem, out.parent, {"shrink": "auto"})

    try:
        from mace.codes.crystal.d3.CRYSTALOptToD3 import D3Generator
    except ImportError:
        from CRYSTALOptToD3 import D3Generator

    def newk():
        gen = D3Generator(str(out), "DOSS")
        return {"dimensionality": gen.structure_info.get("dimensionality"),
                "newk": gen._newk_mesh(Path(out).with_suffix(".d12"))}
    res["D3Generator._newk_mesh"] = _call(newk)
    recip = _call(C.reciprocal_lengths, str(out))
    rl = recip.get("result")
    res["reciprocal_lengths"] = {"result": None if rl is None else [_g10(x) for x in rl]} \
        if "result" in recip else recip
    res["transport_standard_is"] = _call(C.transport_standard_is, rl)
    parent = res["parent_newk_is"].get("result")
    parent_is = parent if isinstance(parent, int) else 8
    for cfg in TRANSPORT_CONFIGS:
        tag = json.dumps(cfg, sort_keys=True)
        res["transport_mesh[%s]" % tag] = _call(C.transport_mesh, cfg, parent_is, rl)
        for dim in (1, 2, 3):
            res["transport_k_spacing[%s,dim=%d]" % (tag, dim)] = _call(C.transport_k_spacing, cfg, dim)
    res["transport_mesh[no_recip]"] = _call(C.transport_mesh, {"k_resolution": "standard"}, parent_is, None)
    res["parent_is_used"] = {"result": parent_is}
    # orbitals k choice, each mode but custom; the parent's .d12 text when it is beside
    from mace.orbitals import kchoice
    text = out.read_text(errors="replace")
    d12 = out.with_suffix(".d12")
    d12_text = d12.read_text(errors="replace") if d12.is_file() else None
    for mode in [m for m in C.ORBITALS_KMESH_MODES if m != "custom"]:
        res["choose_kmesh[%s]" % mode] = _call(kchoice.choose_kmesh, text, mode, None, None, d12_text)
    # the Fermi level an SCF's properties deck uses (printed as get_band_info_from_output reads it)
    from mace.utils import fermi_level
    printed = _call(lambda: D3I.get_band_info_from_output(str(out)).get("fermi_energy"))
    res["printed_fermi_au"] = printed
    pv = printed.get("result")
    res["scf_fermi"] = _call(lambda: _fermi(fermi_level.scf_fermi(str(out), pv)))
    return res


def _prop(out, sub):
    from mace.utils import fermi_level
    res = {}
    text = out.read_text(errors="replace")
    printed = _call(_printed_fermi, text)
    res["printed_fermi_au"] = printed
    pv = printed.get("result")
    if sub in ("BAND", "DOSS"):
        res["run_fermi"] = _call(lambda: _fermi(fermi_level.run_fermi(out, pv)))
    else:
        from mace.utils import transport_mesh as TM
        from mace.utils import transport_plot  # noqa: F401 (imported here: its import-time notices are no result)
        res["run_mesh"] = _call(TM.run_mesh, out)
        seebeck = next((p for p in sorted(out.parent.iterdir())
                        if p.name.lower() == out.stem.lower() + ".seebeck.dat"), None)
        if seebeck is None:
            res["transport_files"] = {"result": "no SEEBECK file beside the output"}
        else:
            bl = _call(TM.band_lorenz, seebeck)
            if isinstance(bl.get("result"), float):
                bl["result"] = _g10(bl["result"])
            res["band_lorenz"] = bl
            res["run_out"] = _call(TM.run_out, seebeck)
            res["mesh_note"] = _call(TM.mesh_note, seebeck)
    return res


def _deck(path):
    text = path.read_text(errors="replace")
    lines = text.split("\n")
    D3I = _d3_module("d3_interactive")
    res = {}
    from mace.gui import setup as gui_setup
    res["gui.setup._shrink_of"] = _call(gui_setup._shrink_of, text)
    from mace.submission import resources_suggest
    res["resources_suggest._shrink"] = _call(resources_suggest._shrink, text)
    from mace.utils import settings_extractor

    def shrink_setting():
        s = settings_extractor.extract_input_settings(path)
        return {"shrink_factor": s.get("calculation_parameters", {}).get("shrink_factor"),
                "extraction_error": s.get("extraction_error")}
    res["settings_extractor.extract_input_settings"] = _call(shrink_setting)
    from mace.workflow.dummy_file_creator import DummyFileCreator
    settings = {}
    res["DummyFileCreator._extract_shrink"] = _call(
        lambda: [DummyFileCreator()._extract_shrink(text.split("\n"), settings), settings][1])
    from mace.defects import deck_edit
    res["defects.host_shrink"] = _call(lambda: deck_edit.host_shrink(deck_edit.classify_host(text)[0]))
    # classify_host refuses most decks (molecules, OPTGEOM, FREQCALC, ...): host_shrink reads only
    # .lines and .block3_start, so the same reader runs on the whole deck as block 3 as well
    whole = types.SimpleNamespace(lines=lines, block3_start=0)
    res["defects.host_shrink[whole_deck]"] = _call(deck_edit.host_shrink, whole)
    from mace.codes.crystal.d12 import soc_ecp
    logged = []
    res["soc_ecp._monkhorst_equals_gilat"] = _call(
        lambda: {"lines_changed": [[i, a, b] for i, (a, b) in enumerate(zip(
            lines, soc_ecp._monkhorst_equals_gilat(lines, logged.append))) if a != b],
            "log": logged})
    for doss in (False, True):
        for dim in ((None,) if not doss else (None, 0, 1, 2, 3)):
            res["extract_shrink_from_d12[for_doss=%s,dim=%s]" % (doss, dim)] = _call(
                D3I.extract_shrink_from_d12, str(path), for_doss=doss, dimensionality=dim)
    return res


def _cif(path):
    from ase.io import read
    from mace.calculators import dftb, tasks
    from mace.calculators.base import CalcSpec
    res = {}
    r = _call(lambda: read(str(path)))  # noqa: F841 (the structure itself is the input, not the result)
    if "raised" in r:
        return {"read": r}
    atoms = read(str(path))
    per = tasks.periodicity(atoms)
    res["facts"] = {"pbc": [bool(x) for x in atoms.pbc], "periodicity": per, "natoms": len(atoms)}
    for tag, opts in (("default", {}), ("density10", {"kpoint_density": 10.0}),
                      ("explicit3", {"kpts": "3"}), ("explicit323", {"kpts": "3,2,3"})):
        spec = CalcSpec(backend="dftb", options=dict(opts))
        res["dftb._kpts[%s]" % tag] = _call(dftb._kpts, atoms, spec, per)
    return res


def produce(case, ctx):
    grid = case.params.get("grid")
    if grid:
        arts = {"rule_a": _rule_a, "rule_b": _rule_b, "readers": _readers_grid}[grid]()
        return arts
    path = _stage(case, ctx)
    kind = case.params["kind"]
    if kind == "prop":
        return {"kpoints.json": _prop(path, Path(case.params["src"]).parent.name)}
    func = {"scf": _scf, "deck": _deck, "cif": _cif}[kind]
    return {"kpoints.json": func(path)}
