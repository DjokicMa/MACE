"""PB-A2: the cell builders live in ``mace/builder/cell.py`` (decision 47); ``mace/gui/builders.py`` is
their lazy shim and keeps ``file_details`` (BUILDER §1.1, BK1, BK4, BK12, BK85, BK96, BK100, §14 PB-A2 row,
§15.1, PB-X1b X1b-08).

Every expected value is differential (the base's own names, the server's own functions and table, the
builders' own results on the same arrays) or a contract text quoted with its source (V2)."""
import ast
import inspect
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CELL_PY = REPO / "mace" / "builder" / "cell.py"
SHIM_PY = REPO / "mace" / "gui" / "builders.py"
DIAMOND = REPO / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN_BULK = REPO / "examples" / "gui" / "structures" / "hBN.cif"      # layered bulk hBN (P6_3/mmc): a 2D-able base

# dir() of mace.gui.builders at the W16 base (33c60392), before the move, less file_details and dunders
BASE_NAMES = (
    "Any", "Dict", "GRID_STEP", "INTERSTITIAL_MAX", "MAX_ENTRY", "MERGE", "MIN_EMPTY", "NOCTX", "Optional",
    "PLANE_TOL", "Path", "SWEEP", "_NoCtx", "_bulk", "_dataset", "_formula", "_group", "_nearest_distance",
    "_plane_info", "_plane_name", "_planes", "_shortest", "_surface_cells", "_wyckoff_of", "annotations",
    "check_hkl", "check_matrix", "check_periodic", "check_supercell", "clean_job", "defect_info", "defect_sites",
    "defect_supercell", "identity", "interstitial_candidates", "itertools", "lattice_points", "make_defect",
    "nonperiodic_repeats", "np", "result", "slab", "slab_terminations", "standardize", "supercell", "symmetrize",
    "symmetrize_sweep", "symmetry_of", "time")

# BUILDER.md §15.1 kinds table (:629-635): id -> (fn, alias, action_ids, mcp_tool, cli_command, components,
# accepts, produces). cell.symmetrize shares cell.standardize's MCP tool (BK24's listed exception: see
# test_symmetrize_shares_the_standardize_mcp_tool).
KIND_TABLE = {
    "cell.supercell": ("supercell", "supercell", ("build.supercell",), "structure_supercell", "supercell",
                       ("ase",), (1, 2, 3), (1, 2, 3)),
    "cell.slab": ("_slab_arrays", "slab", ("build.slab",), "structure_slab", None, ("ase",), (3,), (2,)),   # slab() 2D
    "cell.defect": ("make_defect", "defect", ("build.defect.vacancy", "build.defect.substitution",
                                              "build.defect.interstitial", "build.defect.antisite"),
                    None, None, ("ase",), (3,), (3,)),
    "cell.standardize": ("standardize", "standardize", ("build.transform",), "structure_standardize", None,
                         ("spglib",), (3, 2), (3, 2)),     # PB-SYM-b1: a 2D cell too (class SYM-T, V1-P456)
    "cell.symmetrize": ("symmetrize", "symmetrize", ("build.symmetrize",), "structure_standardize", None,
                        ("spglib",), (3,), (3,)),
}


def _env():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO)
    return env


def _loaded_after(code):
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180, env=_env(),
                          cwd=str(REPO))
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout


# --- §1.1-§1.2: one body, one home; the lazy shim -------------------------------------------------

def test_every_base_name_is_the_cell_object():
    from mace.builder import cell
    from mace.gui import builders
    for name in BASE_NAMES:
        assert getattr(builders, name) is getattr(cell, name), name
    assert set(BASE_NAMES) <= set(dir(builders))
    from mace.gui.builders import _formula, _plane_name, _shortest
    assert (_formula, _plane_name, _shortest) == (cell._formula, cell._plane_name, cell._shortest)
    with pytest.raises(AttributeError):
        builders.no_such_builder


def test_file_details_stays_in_the_gui():
    from mace.builder import cell
    from mace.gui import builders
    assert "file_details" in vars(builders) and builders.file_details.__module__ == "mace.gui.builders"
    assert not hasattr(cell, "file_details")
    assert "def file_details(" in SHIM_PY.read_text() and "def file_details(" not in CELL_PY.read_text()


def test_bk1_the_shim_imports_no_builder_until_used():
    out = _loaded_after("import sys, mace.gui.builders as b\n"
                        "print(sorted(m for m in sys.modules if m.startswith('mace.builder')))\n"
                        "b.supercell\n"
                        "print(sorted(m for m in sys.modules if m.startswith('mace.builder')))")
    before, after = out.splitlines()[-2:]
    assert before == "[]"
    assert "'mace.builder.cell'" in after          # laziness proven: the first use loads it


def test_bk1_gui_server_import_loads_no_builder():
    pytest.importorskip("ase")
    out = _loaded_after("import sys, mace.gui.server\n"
                        "print(sorted(m for m in sys.modules if m.startswith('mace.builder')))")
    assert out.splitlines()[-1] == "[]"


def _module_level_imports(tree):
    for node in tree.body:
        for n in ast.walk(node) if isinstance(node, (ast.If, ast.Try)) else [node]:
            if isinstance(n, ast.Import):
                yield from (a.name for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                yield n.module or ""


def test_cell_py_is_an_area_module_without_relative_imports():
    tree = ast.parse(CELL_PY.read_text(encoding="utf-8"))
    assert all(n.level == 0 for n in ast.walk(tree) if isinstance(n, ast.ImportFrom))
    assert any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "BUILDER_AREA" for t in n.targets)
               and getattr(n.value, "value", None) is True for n in tree.body)
    for name in _module_level_imports(tree):                     # BK4
        top = name.split(".")[0]
        assert top in sys.stdlib_module_names or top in ("numpy", "__future__") or name.startswith("mace.builder"), name
    shim = ast.parse(SHIM_PY.read_text(encoding="utf-8"))
    assert not [n for n in _module_level_imports(shim) if n.startswith("mace.builder")]     # BK1


# --- BK85: the literal BUILD_KINDS equals the registry's aliased kinds --------------------------------

def test_bk85_build_kinds_equal_the_registry_table():
    pytest.importorskip("ase")
    from mace import builder
    from mace.gui import server
    derived = {k.alias: (inspect.unwrap(builder.resolve(k.fn)).__name__, k.pool, k.hidden)    # slab: _slab_arrays
               for k in builder.kinds(include_hidden=True) if k.alias}
    literal = {alias: (b.fn, b.always_pool, b.test_only) for alias, b in server.BUILD_KINDS.items()}
    assert derived == literal


# --- BK96, BK12/BK100: the CLI and the MCP tools reach the moved functions ---------------------------

def test_bk96_mace_supercell_calls_the_cell_function(monkeypatch):
    pytest.importorskip("ase")
    from mace.builder import cell
    from mace.gui import builders as B          # as mace/utils/supercell_cli.py imports it
    from mace.utils import supercell_cli
    assert B.supercell is cell.supercell
    calls = []
    real = cell.supercell

    def spy(*a, **kw):
        calls.append(kw.get("matrix"))
        return real(*a, **kw)
    monkeypatch.setattr(cell, "supercell", spy)   # the shim forwards on every use, so the CLI meets the spy
    supercell_cli.build(DIAMOND, [2, 1, 1])
    assert len(calls) == 1


def test_bk12_mcp_structure_tools_reach_the_same_objects():
    from mace.builder import cell
    from mace.gui import builders
    src = (REPO / "mace" / "mcp_server" / "tools" / "structure.py").read_text()
    used = set(re.findall(r"\bbuilders\.([A-Za-z_]\w*)\(", src))
    assert {"supercell", "standardize", "symmetrize", "slab"} <= used
    for name in used:
        assert getattr(builders, name) is getattr(cell, name), name


# --- X1b-08: the server's estimates and cell.py's give equal results --------------------------------

def _diamond(path=DIAMOND):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from mace.core.structure import Structure
    from mace.gui import server, structures
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = structures.read_structure(path)             # the GUI's reader, as server._cached_payload uses it
    atoms = server._atoms_of(data["cell"], data["frac"], data["numbers"], tuple(data["pbc"]), data.get("cart"))
    src = server._Source(atoms, path.stem, "path", path.name, None, payload=data)
    return src, Structure.from_ase(atoms, pbc=tuple(bool(p) for p in atoms.pbc))


I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
M2 = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
ROT = [[1, -1, 0], [1, 1, 0], [0, 0, 1]]
ESTIMATE_CASES = [
    ("supercell", {"matrix": M2}, {"supercell.matrix": M2}),
    ("supercell", {"matrix": ROT}, {"supercell.matrix": ROT}),
    ("slab", {"hkl": [0, 0, 1], "layers": 5}, {"slab.hkl": [0, 0, 1], "slab.layers": 5}),
    ("slab", {"hkl": [0, 0, 1], "layers": 7, "symmetric": True}, {"slab.hkl": [0, 0, 1], "slab.layers": 7,
                                                                   "slab.symmetric": True}),
    ("defect", {"kind": "vacancy", "site": 0, "matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]},
     {"defect.kind": "vacancy", "defect.site": (0,), "defect.matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}),
    ("defect", {"kind": "substitution", "site": 3, "element": "Si"},
     {"defect.kind": "substitution", "defect.site": (3,), "defect.element": ("Si",), "defect.matrix": I3}),
    ("defect", {"kind": "interstitial", "element": "C", "position": [0.5, 0.5, 0.5]},
     {"defect.kind": "interstitial", "defect.element": ("C",), "defect.position": [0.5, 0.5, 0.5]}),
    ("standardize", {"kind": "primitive"}, {"standardize.kind": "primitive"}),
    ("standardize", {"kind": "conventional", "symprec": 0.01}, {"standardize.kind": "conventional",
                                                                "standardize.symprec": 0.01}),
    ("standardize", {"kind": "niggli"}, {"standardize.kind": "niggli"}),
    ("symmetrize", {"symprec": 1e-3}, {"symmetrize.symprec": 1e-3}),
]


@pytest.mark.parametrize("name,params,values", ESTIMATE_CASES)
def test_x1b08_estimates_agree_with_the_server(name, params, values):
    import numpy as np
    src, source = _diamond()
    from mace.builder import cell
    from mace.builder.base import Estimate
    from mace.gui import server
    want = getattr(server, f"_{name}_estimate")(src, params)
    got = getattr(cell, f"{name}_estimate")(source, values)
    assert isinstance(got, Estimate)
    assert got.n_atoms == want["n"]
    if "cell" in want:
        assert np.allclose(np.asarray(got.cell, float), np.asarray(want["cell"], float), rtol=0, atol=1e-9)
    else:
        assert got.cell is None


REFUSAL_CASES = [
    ("supercell", {"matrix": [[31, 0, 0], [0, 1, 0], [0, 0, 1]]},
     {"supercell.matrix": [[31, 0, 0], [0, 1, 0], [0, 0, 1]]}),
    ("supercell", {"matrix": [[30, -30, 0], [30, 30, 0], [0, 0, 30]]},
     {"supercell.matrix": [[30, -30, 0], [30, 30, 0], [0, 0, 30]]}),                  # above MAX_BUILD_ATOMS
    ("slab", {"hkl": [0, 0, 0]}, {"slab.hkl": [0, 0, 0]}),
    ("slab", {"layers": 0}, {"slab.layers": 0}),
    ("defect", {"kind": "substitution", "site": 0, "element": "C"},
     {"defect.kind": "substitution", "defect.site": (0,), "defect.element": ("C",)}),
    ("defect", {"kind": "antisite", "site": 0}, {"defect.kind": "antisite", "defect.site": (0,)}),
    ("defect", {"kind": "vacancy", "site": 8}, {"defect.kind": "vacancy", "defect.site": (8,)}),
    ("standardize", {"kind": "primitive", "symprec": 0.9}, {"standardize.kind": "primitive",
                                                            "standardize.symprec": 0.9}),
    ("symmetrize", {"symprec": -1}, {"symmetrize.symprec": -1}),
]


@pytest.mark.parametrize("name,params,values", REFUSAL_CASES)
def test_x1b08_estimate_refusals_agree_with_the_server(name, params, values):
    src, source = _diamond()
    from mace.builder import cell
    from mace.gui import server
    with pytest.raises(ValueError) as want:
        getattr(server, f"_{name}_estimate")(src, params)
    with pytest.raises(ValueError) as got:
        getattr(cell, f"{name}_estimate")(source, values)
    assert str(got.value) == str(want.value)


def test_x1b08_limits_and_symprec_check_agree():
    pytest.importorskip("ase")
    from mace.builder import cell
    from mace.gui import editor, server
    assert cell.MAX_BUILD_ATOMS == server.MAX_BUILD_ATOMS
    for v in (1e-6, 0.5, 1e-3, "0.01", 0.99e-6, 0.51, -1, float("nan"), float("inf"), "x", None):
        try:
            want = ("ok", editor.check_symprec(v))
        except ValueError as exc:
            want = ("refused", str(exc))
        try:
            got = ("ok", cell._check_symprec(v))
        except ValueError as exc:
            got = ("refused", str(exc))
        assert got == want, v


# --- §15.1: the five kinds -----------------------------------------------------------------------------

def _action_ids():
    js = (REPO / "mace" / "gui" / "static" / "js" / "actions.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid: "([\w.]+)"', js))
    m = re.search(r"\[((?:\s*\"\w+\",?)+)\]\.forEach\(\(d\) => register\(\{ id: "
                  r"`build\.defect\.\$\{d\.toLowerCase\(\)\}`", js)
    assert m, "the defect actions' template moved"
    ids |= {"build.defect." + d.lower() for d in re.findall(r'"(\w+)"', m.group(1))}
    return ids


def test_the_five_cell_kinds_follow_the_table():
    from mace import builder
    found = {k.id: k for k in builder.kinds()}
    actions = _action_ids()
    for kid, (fn, alias, action_ids, mcp_tool, cli, components, accepts, produces) in KIND_TABLE.items():
        k = found[kid]
        assert k.fn == "mace.builder.cell:" + fn and k.estimate == "mace.builder.cell:%s_estimate" % kid.split(".")[1]
        assert (k.alias, k.action_ids, k.mcp_tool, k.cli_command) == (alias, action_ids, mcp_tool, cli), kid
        assert (k.components, k.accepts, k.produces) == (components, accepts, produces), kid
        assert (k.group, k.calling, k.pool, k.replay, k.placement, k.panel, k.hidden) == (
            "cell", "arrays", False, "exact", None, None, False), kid
        assert set(k.action_ids) <= actions, kid
        assert all(s.scope == "builder" and s.record for s in k.params), kid
        assert callable(builder.resolve(k.fn)) and callable(builder.resolve(k.estimate))


def test_symmetrize_shares_the_standardize_mcp_tool():
    """BUILDER §15.1 gives cell.symmetrize mcp_tool="structure_standardize" (kind="symmetrize",
    structure.py), the tool cell.standardize declares; BK24 allows exactly that shared tool (FIX-PB-A2(a)), so
    BK97 generates no second tool for symmetrize (BK12). Any other kind naming it still raises."""
    import dataclasses
    from mace import builder
    from mace.builder.base import KindError
    from mace.builder.kinds import check_unique
    sym, std = builder.get("cell.symmetrize"), builder.get("cell.standardize")
    assert sym.mcp_tool == std.mcp_tool == "structure_standardize"
    check_unique([(std, "mace.builder.kinds.cell"), (sym, "mace.builder.kinds.cell")])
    other = dataclasses.replace(builder.get("cell.defect"), mcp_tool="structure_standardize")
    with pytest.raises(KindError, match="BK24: MCP tool 'structure_standardize'"):
        check_unique([(std, "mace.builder.kinds.cell"), (sym, "mace.builder.kinds.cell"),
                      (other, "mace.builder.kinds.cell")])


def test_registry_supercell_equals_the_builder():
    pytest.importorskip("ase")
    import numpy as np
    from mace import builder
    from mace.gui import builders
    _, source = _diamond()
    m = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    built = builder.run(builder.get("cell.supercell"), source=source, values={"supercell.matrix": m})
    atoms = source.to_ase(vacuum=15.0)
    ref = builders.supercell(cell=np.asarray(atoms.cell[:], float), frac=atoms.get_scaled_positions(wrap=False),
                             numbers=np.asarray(atoms.numbers), pbc=tuple(source.pbc), matrix=m)
    s = built.structure
    assert list(s.numbers) == [int(z) for z in ref["numbers"]]
    assert np.allclose(np.asarray(s.lattice, float), ref["cell"], rtol=0, atol=1e-9)
    assert np.allclose(np.asarray(s.positions, float), ref["frac"] @ ref["cell"], rtol=0, atol=1e-9)
    assert built.summary == ref["summary"]


# FIX-PB-A2(b): cell.slab's registry body is cell._slab_arrays, slab()'s result declared 2D, so BK20 builds a
# 2D Structure (BK19: produces (2,), §15.1; CORE I2: z-normal; I3: no vacuum vector), while slab() itself,
# which the GUI, mace supercell and the MCP tool call, keeps its 3D box (BK12).
@pytest.mark.parametrize("path,hkl,layers", [(DIAMOND, (0, 0, 1), 5), (DIAMOND, (1, 1, 1), 6),
                                             (HBN_BULK, (0, 0, 1), 3)])
def test_registry_slab_is_2d_with_slab_positions(path, hkl, layers):
    pytest.importorskip("ase")
    import numpy as np
    from mace import builder
    from mace.builder import cell
    _, source = _diamond(path)
    built = builder.run(builder.get("cell.slab"), source=source,
                        values={"slab.hkl": list(hkl), "slab.layers": layers})
    atoms = source.to_ase(vacuum=15.0)
    ref = cell.slab(cell=np.asarray(atoms.cell[:], float), frac=atoms.get_scaled_positions(wrap=False),
                    numbers=np.asarray(atoms.numbers), pbc=tuple(source.pbc), hkl=hkl, layers=layers)
    assert ref["pbc"] == [True, True, True]                 # slab() unchanged: today's 3D box with vacuum
    s = built.structure
    assert s.periodicity == 2 and tuple(s.pbc) == (True, True, False) and s.lattice[2] is None
    a, b = (np.asarray(v, float) for v in s.lattice[:2])
    assert abs(a[1]) < 1e-9 and abs(a[2]) < 1e-9 and abs(b[2]) < 1e-9 and a[0] > 0 and b[1] > 0   # CORE I2
    assert np.allclose([a, b], ref["cell"][:2], rtol=0, atol=1e-9)
    assert list(s.numbers) == [int(z) for z in ref["numbers"]]
    assert np.allclose(np.asarray(s.positions, float), ref["frac"] @ ref["cell"], rtol=0, atol=1e-9)
    assert built.summary == ref["summary"]


def test_slab_arrays_is_slab_declared_2d():
    """BK12: the GUI table, the shim and the MCP tool keep slab() itself; only the kind names _slab_arrays."""
    import inspect
    import numpy as np
    from mace import builder
    from mace.builder import cell
    from mace.gui import builders, server
    assert builders.slab is cell.slab and server.BUILD_KINDS["slab"].fn == "slab"
    assert builder.get("cell.slab").fn == "mace.builder.cell:_slab_arrays"
    assert inspect.unwrap(builder.resolve(builder.get("cell.slab").fn)) is cell.slab
    src, _ = _diamond()
    kw = dict(cell=np.asarray(src.atoms.cell[:], float), frac=src.atoms.get_scaled_positions(wrap=False),
              numbers=np.asarray(src.atoms.numbers), hkl=(1, 1, 0), layers=4)
    ref, got = cell.slab(**kw), cell._slab_arrays(**kw)
    assert got["pbc"] == [True, True, False] and ref["pbc"] == [True, True, True]
    assert set(got) == set(ref)
    for key in ref:
        if key != "pbc":
            assert np.array_equal(got[key], ref[key]) if key in ("cell", "frac", "numbers") else got[key] == ref[key]


def _refusals(kind_id, source, values):
    from mace import builder
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as exc:
        builder.run(builder.get(kind_id), source=source, values=values)
    return [r.reason for r in exc.value.refusals]


def test_cell_refusals():
    pytest.importorskip("ase")
    from mace import builder
    _, source = _diamond()
    # R-cell-1 (BUILDER.md:660): "{kind} needs a site" / "An interstitial needs a position"
    assert "Vacancy needs a site" in _refusals("cell.defect", source, {"defect.kind": "vacancy"})
    assert "An interstitial needs a position" in _refusals("cell.defect", source, {
        "defect.kind": "interstitial", "defect.element": ["C"]})
    # R-cell-2 (server.py _defect_args): "Pick a different element"; diamond's atom 1 is carbon
    assert _refusals("cell.defect", source, {"defect.kind": "substitution", "defect.site": [1],
                                             "defect.element": ["C"]}) == ["Pick a different element"]
    # R-cell-3 (CODES §9 step 6): "{label} needs a value", the label of supercell.matrix
    (spec,) = builder.get("cell.supercell").params
    assert _refusals("cell.supercell", source, {}) == [f"{spec.label} needs a value"]
    # R-cell-4 (server.py _defect_args): "Pick an element"
    assert _refusals("cell.defect", source, {"defect.kind": "antisite", "defect.site": [1]}) == ["Pick an element"]
    # BK103: the function's own ValueError text (builders.check_matrix)
    assert _refusals("cell.supercell", source, {"supercell.matrix": [[0, 1, 0], [1, 0, 0], [0, 0, 1]]}) == [
        "The matrix must have a positive determinant"]


def test_termination_choices_are_the_slab_terminations():
    from mace.builder import cell
    from mace.core.selection import OfferContext
    from mace.gui import builders
    src, source = _diamond()
    a = src.atoms
    for hkl in ([0, 0, 1], [1, 1, 1]):
        want = builders.slab_terminations(a.cell.array, a.get_scaled_positions(), a.numbers, hkl)["terminations"]
        got = cell.termination_choices({"slab.hkl": tuple(hkl)}, OfferContext(structure=source))
        assert [c.label for c in got] == [t["name"] for t in want]
        assert [c.value for c in got] == [str(t["index"]) for t in want] and all(c.offered for c in got)
    assert cell.termination_choices({"slab.hkl": (0, 0, 1)}, None) == []


# --- O3: the hidden test kind -------------------------------------------------------------------------

def test_identity_resolves_to_the_cell_function():
    from mace import builder
    from mace.builder import cell
    k = builder.get("test.identity")
    assert k.fn == "mace.builder.cell:identity" and builder.resolve(k.fn) is cell.identity
    assert k.hidden and "test.identity" not in [x.id for x in builder.kinds()]
