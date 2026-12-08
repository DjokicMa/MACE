"""Every properties calculation type is named wherever the properties types are listed.

A properties type (a .d3 run of ``mace opt2d3``) is registered in the kind table and in the tables
of the routes that offer it: Calculation Setup's numbered group, the resources and scratch
defaults, the buckets, plan files, the MCP tools, Batch Setup, the workflow builder, the site
settings and the suite. Three checks, each over every properties kind of the kind table, so a new
type is red here until it is on every route:

* the named tables (``TABLES``);
* the default settings: the engine, the planner and quick start give ``get_default_d3_config``'s;
* the source lines: a line of the product that lists BAND, DOSS and ORBITALS together lists every
  properties type added after ORBITALS too (comment lines aside).
"""
import importlib
import importlib.util
import re

import pytest

from conftest import REPO_ROOT
from mace.core.calc_types import kinds

PROPERTIES = tuple(k.name for k in kinds(domains={"electronic"}) if k.stage == "properties")
# the types registered after ORBITALS (1.1.7 on): the ones the source-line check looks for
LATER = PROPERTIES[PROPERTIES.index("ORBITALS") + 1:]
HALVES = {"CHARGE+POTENTIAL": ("CHARGE", "POTENTIAL")}


def test_the_bonding_populations_are_a_properties_kind():
    """COOP is the eighth properties type of opt2d3's menu and of Calculation Setup's group (after ORBITALS)."""
    from mace.core.calc_types import get_kind
    from mace.workflow.common.constants import SETUP_CALC_GROUPS
    kind = get_kind("COOP")
    assert (kind.stage, kind.depends_on, kind.optional) == ("properties", ("SP", "OPT"), True)
    assert kind.produces == frozenset({"bonding_populations"}) and kind.title == "Bonding Populations (COOP/COHP)"
    assert PROPERTIES[PROPERTIES.index("ORBITALS") + 1] == "COOP"
    rows = [g[3] for g in SETUP_CALC_GROUPS if g[0] == "properties"][0]
    assert rows[7] == ("COOP", 8, "Bonding populations (COOP/COHP)")


def test_the_structure_factors_are_a_properties_kind():
    """XFAC is the ninth properties type of opt2d3's menu and of Calculation Setup's group (after COOP)."""
    from mace.core.calc_types import get_kind
    from mace.workflow.common.constants import SETUP_CALC_GROUPS
    kind = get_kind("XFAC")
    assert (kind.stage, kind.depends_on, kind.optional) == ("properties", ("SP", "OPT"), True)
    assert kind.produces == frozenset({"structure_factors"}) and kind.title == "X-ray Structure Factors (XFAC)"
    assert PROPERTIES[PROPERTIES.index("COOP") + 1] == "XFAC"
    rows = [g[3] for g in SETUP_CALC_GROUPS if g[0] == "properties"][0]
    assert rows[8] == ("XFAC", 9, "X-ray structure factors and diffraction (XFAC)")
    assert [r[1] for r in rows][:9] == list(range(1, 10))


def _attr(module, name):
    return getattr(importlib.import_module(module), name)


def _setup_group():
    groups = _attr("mace.workflow.common.constants", "SETUP_CALC_GROUPS")
    return [row[0] for g in groups if g[0] == "properties" for row in g[3]]


def _build_suite():
    spec = importlib.util.spec_from_file_location("build_suite_census", REPO_ROOT / "examples" / "gui" / "build_suite.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FOLLOW_D3


# (the table's name, how to read the names it lists)
TABLES = [
    ("constants.CALC_TYPES", lambda: _attr("mace.workflow.common.constants", "CALC_TYPES")),
    ("constants.D3_CALC_TYPES", lambda: _attr("mace.workflow.common.constants", "D3_CALC_TYPES")),
    ("constants.OPTIONAL_CALC_TYPES", lambda: _attr("mace.workflow.common.constants", "OPTIONAL_CALC_TYPES")),
    ("constants.SETUP_CALC_GROUPS", _setup_group),
    ("constants.SLURM_RESOURCE_DEFAULTS", lambda: _attr("mace.workflow.common.constants", "SLURM_RESOURCE_DEFAULTS")),
    ("constants.SCRATCH_DIR_DEFAULTS", lambda: _attr("mace.workflow.common.constants", "SCRATCH_DIR_DEFAULTS")),
    ("detect.PROPERTY_CALC_TYPES", lambda: _attr("mace.codes.crystal.detect", "PROPERTY_CALC_TYPES")),
    ("classify.CALC_TYPE_TO_BUCKET", lambda: _attr("mace.codes.crystal.classify", "CALC_TYPE_TO_BUCKET")),
    ("spec.PLAN_D3_TYPES", lambda: _attr("mace.workflow.spec", "PLAN_D3_TYPES")),
    ("next.OPT2D3_KINDS", lambda: _attr("mace.codes.next", "OPT2D3_KINDS")),
    ("mcp setup.D3_CALCS", lambda: _attr("mace.mcp_server.tools.setup", "D3_CALCS")),
    ("gui.setup.CALC_TYPES[opt2d3]", lambda: _attr("mace.gui.setup", "CALC_TYPES")["opt2d3"]),
    ("gui.batch.FOLLOWUPS", lambda: _attr("mace.gui.batch", "FOLLOWUPS")),
    ("gui.batch.D3_TYPES", lambda: _attr("mace.gui.batch", "D3_TYPES")),
    ("gui.batch.BUCKET_TYPE", lambda: _attr("mace.gui.batch", "BUCKET_TYPE").values()),
    ("gui.workflow_build.CALC_HELP", lambda: _attr("mace.gui.workflow_build", "CALC_HELP")),
    ("site.PROP_TYPES", lambda: _attr("mace.submission.site", "PROP_TYPES")),
    ("resources_suggest.PROP_WORK", lambda: _attr("mace.submission.resources_suggest", "PROP_WORK")),
    ("examples_suite.CALC_TYPES", lambda: _attr("mace.examples_suite", "CALC_TYPES")),
    ("build_suite.FOLLOW_D3", _build_suite),
]


@pytest.mark.parametrize("kind", PROPERTIES)
@pytest.mark.parametrize("table", [t[0] for t in TABLES])
def test_every_table_names_every_properties_type(table, kind):
    names = set(dict(TABLES)[table]())
    halves = HALVES.get(kind, ())
    assert kind in names or (halves and set(halves) <= names), f"{table} does not name {kind}"


@pytest.mark.parametrize("kind", PROPERTIES)
def test_every_route_starts_from_opt2d3s_default(kind):
    """One default table: the engine's follow-up, the planner and quick start hold what
    ``get_default_d3_config`` returns for a type added in 1.1.7 (the older types' workflow defaults
    are pinned by their own tests), and that default is valid."""
    from mace.codes.crystal.d3 import d3_config
    default = d3_config.get_default_d3_config(kind)
    assert default.get("calculation_type") == kind and d3_config.validate_d3_config(default)[0]
    if kind not in LATER:
        return
    from mace.run_mace import _get_basic_d3_config_for_quick_start
    from mace.workflow.engine import WorkflowEngine
    from mace.workflow.planner import WorkflowPlanner
    assert WorkflowEngine.__new__(WorkflowEngine)._get_default_d3_config(kind) == default
    assert WorkflowEngine.__new__(WorkflowEngine)._get_default_d3_config(kind + "2") == default
    assert WorkflowPlanner.__new__(WorkflowPlanner)._get_basic_d3_config(kind) == default
    assert _get_basic_d3_config_for_quick_start(kind) == default


@pytest.mark.parametrize("kind", PROPERTIES)
def test_the_planner_and_the_scripts_know_every_properties_type(kind):
    from mace.submission import site
    from mace.workflow.planner import WorkflowPlanner
    planner = WorkflowPlanner.__new__(WorkflowPlanner)
    assert kind in planner._get_available_calc_types(["OPT", "SP"])
    assert planner._validate_numbered_calc_addition(["OPT", "SP"], kind)
    assert planner.get_required_scripts(kind) == ["submit_prop.sh"]
    assert site.type_kind(kind) == "prop" and site.base_calc_type(kind.lower() + "2") == kind
    from mace.gui import batch, setup, workflow_build
    assert workflow_build.calc_kind(kind + "2") == "d3"
    for half in HALVES.get(kind, (kind,)):
        assert setup.mode_for("x.out", half) == "opt2d3" and batch.followup_mode(half) == "opt2d3"


# ------------------------------------------------------------------ the source lines
SOURCES = ([p for p in sorted((REPO_ROOT / "mace").rglob("*.py"))]
           + [p for p in sorted((REPO_ROOT / "mace" / "gui" / "static").rglob("*.js")) if "vendor" not in p.parts]
           + sorted((REPO_ROOT / "examples" / "gui").glob("*.py")) + [REPO_ROOT / "mace_cli"])
_WORD = {k: re.compile(r"(?<![A-Za-z_])%s(?![A-Za-z_])" % re.escape(k)) for k in ("BAND", "DOSS", "ORBITALS") + LATER}
# a comment line is prose, not a list (the docstrings and the help texts that list the types are checked)
_COMMENT = re.compile(r"^\s*(#|//|/?\*)")


def _listing_lines():
    for path in SOURCES:
        rel = path.relative_to(REPO_ROOT).as_posix()
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for n, line in enumerate(lines, 1):
            if all(_WORD[k].search(line) for k in ("BAND", "DOSS", "ORBITALS")) and not _COMMENT.match(line):
                # a list wrapped over lines is one list: a line that ends in a comma goes on on the next
                i = n
                while line.rstrip().endswith(",") and i < len(lines):
                    line, i = line + " " + lines[i].strip(), i + 1
                yield rel, n, line


def test_the_census_reads_the_known_lists():
    found = {rel for rel, _, _ in _listing_lines()}
    assert {"mace/workflow/spec.py", "mace/gui/batch.py", "mace/gui/static/app.js", "mace/queue/manager.py",
            "mace/gui/static/js/batch/panel.js", "mace/workflow/planner.py"} <= found


@pytest.mark.parametrize("kind", LATER)
def test_a_line_that_lists_the_properties_types_lists_the_new_ones(kind):
    missing = [f"{rel}:{n}: {line.strip()[:120]}" for rel, n, line in _listing_lines() if not _WORD[kind].search(line)]
    assert not missing, "\n".join(missing)


# ------------------------------------------------------------------ the run names
# opt2d3 names a properties deck <base>_<type> (and <base>_charge_pato for the difference density's second deck).
# The rules that read such a name back: each knows every properties type.
def _tokens():
    """(type, the name's tail) of every properties type: the lower-case type, and the halves of a pair."""
    out = []
    for kind in PROPERTIES:
        out += [(kind, t.lower()) for t in (kind,) + HALVES.get(kind, ())]
    return out + [("CHARGE+POTENTIAL", "charge_pato")]


@pytest.mark.parametrize("kind, tail", _tokens())
def test_a_properties_run_name_is_read_back(kind, tail):
    from mace.codes.crystal.detect import calc_type_from_filename
    from mace.database.materials import create_material_id_from_file
    from mace.gui import filekind, related
    from mace.submission import local_run, resources_suggest
    name = f"mat_{tail}"
    assert calc_type_from_filename(name + ".out") == kind
    assert create_material_id_from_file(name + ".out") == "mat"         # the run is filed under its material
    assert local_run.parent_matches("mat_sp", name)                     # mace run hands it its SCF's .f9
    assert related.material_of(name) == "mat"                           # the GUI finds the files of its material
    if tail not in ("charge", "potential"):                             # the full names opt2d3 writes
        assert "_" + tail in filekind._PROPS_STEP_SUFFIXES              # the Properties page names its parent
    assert "_" + tail in resources_suggest._D3_SUFFIXES                 # the size comes from its parent's output
