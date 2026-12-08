"""The submission, detection and GUI calculation-type views are bound to mace.core.calc_types (P1-B2).

Every value, order and type is the 1.1.6 literal (copied from the 1.1.6 source text, not derived from
the table, which would make the check circular); the module sources are checked to name the table.
"""
import ast
import json
import subprocess
import sys

import pytest

from helpers import REPO_ROOT
# every view module is imported before the test kind is registered (a later import would compute its
# views with that kind present)
from mace.core import calc_types as CT
from mace.examples_suite import CALC_TYPES as EXAMPLE_CALC_TYPES
from mace.gui import workflow_build
from mace.properties import inventory
from mace.submission import resources_suggest, site
from mace.utils import calc_detection

SCF = ("OPT", "SP", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF")
PROP = ("BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP")
SETUP_CALC_TYPES = {"cif2d12": ("OPT", "SP", "FREQ"), "opt2d12": ("SP", "OPT", "FREQ"),
                    "opt2d3": ("BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL",
                               "ORBITALS", "COOP", "XFAC", "SPOLBP")}
EXAMPLES = ("OPT", "SP", "FREQ", "BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP",
            "PHONON_BAND", "PHONON_DOS", "ELASTIC", "EOS", "QHA", "CPHF")
INVENTORY = ("OPT", "SP", "FREQ", "BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP",
             "ELASTIC", "EOS", "QHA", "CPHF")

# (module, attribute, 1.1.6 value)
VIEWS = [
    (site, "SCF_TYPES", SCF),
    (site, "PROP_TYPES", PROP),
    (site, "RESOURCE_TYPES", SCF + PROP),
    (calc_detection, "PROPERTY_CALC_TYPES", PROP),
    (sys.modules["mace.examples_suite"], "CALC_TYPES", EXAMPLES),
    (inventory, "SCF", SCF),
    (inventory, "CALC_TYPES", INVENTORY),
    (inventory, "EVERY", INVENTORY),
    (inventory, "MECHANICS", ("ELASTIC", "EOS", "QHA")),
    (resources_suggest, "SCF_TYPES", SCF),
    (resources_suggest, "PROP_TYPES", PROP),
    (workflow_build, "D3_TYPES", PROP),
]

def _ids(views):
    return [f"{m.__name__.rsplit('.', 1)[-1]}.{a}" for m, a, _ in views]


@pytest.mark.parametrize("mod,name,expected", VIEWS, ids=_ids(VIEWS))
def test_view_value_order_type(mod, name, expected):
    got = getattr(mod, name)
    assert got == expected
    assert type(got) is tuple


def test_inventory_every_is_calc_types():
    assert inventory.EVERY is inventory.CALC_TYPES


def test_gui_setup_views_in_subprocess():
    # importing gui.setup in-process inserts Crystal_d12/Crystal_d3 into sys.path
    code = ("import json; from mace.gui import setup as S; "
            "print(json.dumps({'ct': S.CALC_TYPES, 'tuples': all(type(v) is tuple for v in S.CALC_TYPES.values()), "
            "'dict': type(S.CALC_TYPES) is dict, 'modes': S.MODES, 'default': S.DEFAULT_CALC}))")
    import os
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["ct"] == {k: list(v) for k, v in SETUP_CALC_TYPES.items()}
    assert list(got["ct"]) == list(SETUP_CALC_TYPES)
    assert got["tuples"] and got["dict"]
    assert got["modes"] == ["cif2d12", "opt2d12", "opt2d3"]
    assert got["default"] == {"cif2d12": "OPT", "opt2d12": "SP", "opt2d3": "BAND"}


_SOURCES = {
    "mace/submission/site.py": ("SCF_TYPES", "PROP_TYPES"),
    "mace/codes/crystal/detect.py": ("PROPERTY_CALC_TYPES",),
    "mace/examples_suite.py": ("CALC_TYPES",),
    "mace/properties/inventory.py": ("SCF", "CALC_TYPES"),
    "mace/submission/resources_suggest.py": ("SCF_TYPES", "PROP_TYPES"),
    "mace/gui/workflow_build.py": ("D3_TYPES",),
    "mace/gui/setup.py": ("CALC_TYPES",),
}


@pytest.mark.parametrize("rel", sorted(_SOURCES))
def test_views_are_bound_not_literal(rel):
    src = (REPO_ROOT / rel).read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            n = node.targets[0].id
            if n in _SOURCES[rel]:
                found.add(n)
                try:
                    ast.literal_eval(node.value)
                except ValueError:
                    pass
                else:
                    pytest.fail(f"{rel}: {n} is still a literal")
    assert found == set(_SOURCES[rel])
    needle = "mace.core import calc_types" if rel.endswith("detect.py") else "mace.core.calc_types"
    assert needle in src


def _run_isolated(code, cwd):
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=str(cwd), capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()


def test_calc_detection_loads_by_path_without_mace(isolated_dir):
    path = str(REPO_ROOT / "mace" / "utils" / "calc_detection.py")
    code = ("import sys, importlib.util as u\n"
            f"s = u.spec_from_file_location('_mace_calc_detection', {path!r})\n"
            "m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            "print(m.PROPERTY_CALC_TYPES); print('mace' in sys.modules)")
    lines = _run_isolated(code, isolated_dir)
    assert lines == [str(PROP), "False"]


def test_soc_ecp_uses_the_mace_package(isolated_dir):
    # decision 24: soc_ecp imports mace plainly (no by-path load); a library module does not bootstrap
    code = ("import sys\n"
            f"sys.path[:0] = [{str(REPO_ROOT / 'Crystal_d12')!r}, {str(REPO_ROOT)!r}]\n"
            "import soc_ecp\n"
            "print(soc_ecp.is_spin_orbit_deck.__module__); print('mace' in sys.modules)")
    lines = _run_isolated(code, isolated_dir)
    assert lines == ["mace.codes.crystal.detect", "True"]
    alone = subprocess.run([sys.executable, "-I", "-c", code.replace(f", {str(REPO_ROOT)!r}]", "]")],
                           cwd=str(isolated_dir), capture_output=True, text=True, timeout=120)
    assert alone.returncode == 1 and "ModuleNotFoundError: No module named 'mace'" in alone.stderr, alone.stderr


def test_no_view_has_md_or_tau():
    for mod, name, _ in VIEWS:
        got = getattr(mod, name)
        assert "MD" not in got and "TAU" not in got, (mod.__name__, name)
    assert "TAU" not in SETUP_CALC_TYPES["opt2d3"]


def test_test_kind_leaves_views_unchanged():
    # views are computed once at import: a kind registered later changes none of them
    before = [(m, a, getattr(m, a)) for m, a, _ in VIEWS]
    kind = CT.CalcKind(name="ZZVIEWTEST", stage="properties", domain="electronic")
    try:
        CT.register_kind(kind, test=True)
        assert "ZZVIEWTEST" in [k.name for k in CT.kinds(domains={"electronic"})]
        for m, a, v in before:
            assert getattr(m, a) == v
    finally:
        CT._reset_test_kinds()
