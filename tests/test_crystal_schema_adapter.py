"""CRYSTAL's site and schema mixins (``mace.codes.crystal.site``, ``mace.codes.crystal.schema``):
pure delegations to the tables MACE already uses, with the frozen Setup and prompt path untouched
(CODES contract §4, §9, §12 A1-A5, §14; decision 58).

Before ``CrystalBackend`` exists the mixins are tested through a probe class. The parts that need
``mace.codes.crystal.backend`` and ``mace.codes.schema`` skip until both are there.
"""
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mace.codes.crystal.schema import CrystalSchema  # noqa: E402
from mace.codes.crystal.site import CrystalSite  # noqa: E402

TIMEOUT = 120
BOGUS = "zz_not_a_key"


class _Probe(CrystalSite, CrystalSchema):
    pass


def _electronic_kinds():
    from mace.core.calc_types import kinds
    return [k.name for k in kinds(domains={"electronic"})]


# ---------------------------------------------------------------- 1, 2: setup_schema (A4, A5, P0 item 10)

def test_setup_schema_is_setups_schema_for_every_mode():
    from mace.gui import clirun
    from mace.gui import setup as gui_setup
    probe = _Probe()
    expected = json.dumps(gui_setup.schema())
    assert gui_setup.MODES
    for mode in gui_setup.MODES:
        got = probe.setup_schema(mode)
        assert json.dumps(got) == expected, mode          # key order kept (no sort_keys)
        assert got["cli_hash"] == clirun.cli_hash()


@pytest.mark.parametrize("mode", ["", "cif2d3", "OPT2D12", "qe", None])
def test_setup_schema_refuses_an_unknown_mode(mode):
    with pytest.raises(ValueError, match="opt2d12"):
        _Probe().setup_schema(mode)


def _item_10_digest(schema, tmp_path):
    """The schema as golden item 10 stores it: cli_hash replaced, serialized by ``item_10._text``,
    normalized and hashed with the harness's own pieces (``run.py``'s ``_normalize_artifacts`` takes
    harness-internal objects, so its steps are repeated here)."""
    from corpus_golden import item_10
    from corpus_golden import normalize as N
    s = dict(schema)
    assert "cli_hash" in s
    s["cli_hash"] = item_10.CLI_HASH_TOKEN
    text = item_10._text(s)
    work = tmp_path / "work"
    table = N.path_table(corpus=None, workdir=work, repo=REPO_ROOT, python=os.path.abspath(sys.executable),
                         home=work / "home", mplconfig=work / "mplconfig", prefixes=(sys.prefix, sys.base_prefix))
    text = N.normalize_text(text, table, tuple(getattr(item_10, "MASKS", ())))
    item_norm = getattr(item_10, "normalize", None)
    if item_norm is not None:
        from corpus_golden.run import CaseContext
        case = next(c for c in item_10.cases(None) if c.id == "schema@json")
        text = item_norm("schema.json", text, CaseContext(REPO_ROOT, None, case, work, work / "home", {}))
    return N.digest(text)


def _item_10_golden():
    from corpus_golden.run import manifest_path, read_manifest
    return read_manifest(manifest_path(10))["schema@json"][1]["artifacts"]["schema.json"]


def test_setup_schema_matches_golden_item_10(tmp_path):
    golden = _item_10_golden()
    assert golden.startswith("sha256:")
    for mode in ("cif2d12", "opt2d12", "opt2d3"):
        assert _item_10_digest(_Probe().setup_schema(mode), tmp_path) == golden, mode


# ---------------------------------------------------------------- 3: the site side (A4)

STAGES = ("scf", "prop")


@pytest.mark.parametrize("stage", STAGES)
def test_job_template_is_the_site_template(stage):
    from mace.submission import local_run, site
    got = _Probe().job_template(stage)
    assert got is site.TEMPLATES[stage]
    assert got == local_run.GENERATORS[stage]
    assert got.is_file()


@pytest.mark.parametrize("stage", ["", "SCF", "properties", "opt", "d3"])
def test_an_unknown_stage_raises_key_error(stage):
    probe = _Probe()
    for call in (probe.job_template, probe.scratch_subdir, lambda s: probe.default_resources(s, "OPT")):
        with pytest.raises(KeyError) as e:
            call(stage)
        assert "scf" in str(e.value) and "prop" in str(e.value)


@pytest.mark.parametrize("stage", STAGES)
def test_scratch_subdir_is_local_runs(stage):
    from mace.submission import local_run
    assert _Probe().scratch_subdir(stage) == local_run.SCRATCH_SUBDIR[stage]


def test_site_tables_are_fresh_subsets_of_known():
    from mace.submission import site
    before = {k: set(v) for k, v in site.KNOWN.items()}
    tables = _Probe().site_tables()
    assert set(tables) == {"crystal", "modules", "resources"}
    assert set(tables) <= set(site.KNOWN)
    for key, values in tables.items():
        assert isinstance(values, set) and values, key
        assert values <= site.KNOWN[key], key
        assert values is not site.KNOWN[key]
    assert tables["crystal"] == site.KNOWN["crystal"]
    assert tables["resources"] == set(site.RESOURCE_TYPES)
    for values in tables.values():
        values.add("zz_changed")
        values.clear()
    assert {k: set(v) for k, v in site.KNOWN.items()} == before
    assert _Probe().site_tables() != tables


def test_default_resources_are_the_templates_sizes():
    from mace.codes.base import Resources
    from mace.submission import site
    kinds = tuple(site.RESOURCE_TYPES)
    assert kinds
    for stage in STAGES:
        want = site.TEMPLATE_RESOURCES[stage]
        for kind in kinds:
            for node_type in (None, "amd24"):
                r = _Probe().default_resources(stage, kind, node_type)
                assert isinstance(r, Resources)
                assert (r.ntasks, r.nodes, r.cpus_per_task, r.mem_form, r.mem) == (
                    want["ntasks"], want["nodes"], want["cpus_per_task"], want["mem_form"], want["mem"])
                assert r.walltime == site.TEMPLATE_WALLTIME[stage]
                assert r.node_type == node_type
                assert r.gpus == 0
        assert _Probe().default_resources(stage, kinds[0]).node_type is None


# ---------------------------------------------------------------- 4: override_keys equals validate_spec's rule

CIF = REPO_ROOT / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"

# The first sequence validate_spec accepts with the kind as a non-first step (a CIF start begins with
# OPT or SP; a kind appears once). TAU is an explicit step after SP (its depends_on).
SEQUENCES = {
    "OPT": ["SP", "OPT"],
    "SP": ["OPT", "SP"],
    "OPT2": ["OPT", "SP", "OPT2"],
    "SP3": ["OPT", "SP", "SP2", "SP3"],
}
NUMBERED = ("OPT2", "SP3")       # validate_spec accepts numbered OPT/SP steps only (STEP_TYPE_RE)


def _sequence(kind):
    return SEQUENCES.get(kind, ["OPT", "SP", kind])


def _refusal(tmp_path, kind):
    from mace.workflow import spec
    shutil.copyfile(CIF, tmp_path / "A.cif")
    seq = _sequence(kind)
    i = seq.index(kind)
    raw = {"version": 1, "inputs": {"type": "cif", "files": ["A.cif"]}, "sequence": seq,
           "steps": {f"{kind}_{i + 1}": {"overrides": {BOGUS: 1}}}}
    with pytest.raises(spec.SpecError) as e:
        spec.validate_spec(raw, tmp_path)
    return str(e.value)


@pytest.mark.parametrize("kind", _electronic_kinds() + list(NUMBERED))
def test_override_keys_is_what_validate_spec_accepts(kind, tmp_path):
    message = _refusal(tmp_path, kind)
    keys = _Probe().override_keys(kind)
    assert isinstance(keys, tuple)
    if kind == "TAU":
        # check_options refuses the key before the override-key rule (spec.py _validate_step)
        m = re.search(r"unknown option\(s\) " + BOGUS + r" \(options: (.*)\)$", message)
        assert m, message
        assert m.group(1) == ", ".join(keys)
    else:
        m = re.search(r"are not read for .* \(it reads: (.*)\)$", message)
        assert m, message
        assert m.group(1) == (", ".join(keys) or "nothing")
    assert BOGUS not in keys


@pytest.mark.parametrize("kind", _electronic_kinds())
def test_numbered_kinds_have_their_base_kinds_keys(kind):
    probe = _Probe()
    for n in (2, 3, 10):
        assert probe.override_keys(f"{kind}{n}") == probe.override_keys(kind)


def test_transport_reads_relaxation_time_and_band_does_not():
    from mace.workflow import spec
    probe = _Probe()
    assert spec.RELAXATION_KEY in probe.override_keys("TRANSPORT")
    assert spec.RELAXATION_KEY in probe.override_keys("TRANSPORT2")
    assert spec.RELAXATION_KEY not in probe.override_keys("BAND")
    assert probe.override_keys("BAND") == tuple(spec.OVERRIDE_KEYS["d3"])
    assert probe.override_keys("zz_unknown") == ()


# ---------------------------------------------------------------- 5: A1 on the mixins

def test_option_specs_are_empty():
    from mace.core.selection import PartialSelection
    probe = _Probe()
    assert probe.option_specs(PartialSelection()) == ()
    for kind in _electronic_kinds() + ["MD", "zz_unknown"]:
        assert probe.option_specs(PartialSelection(code="crystal", calc_type=kind)) == ()


def test_manual_default_raises_key_error_for_every_setting():
    from mace.calculations.deviations import SETTINGS
    probe = _Probe()
    ids = list(SETTINGS) + ["zz.not_a_setting", ""]
    assert len(ids) > 2
    for setting in ids:
        for kind in _electronic_kinds() + ["zz_unknown"]:
            with pytest.raises(KeyError) as e:
                probe.manual_default(setting, kind)
            assert e.value.args == (setting,)


# ---------------------------------------------------------------- 6: A3, importing the mixins loads nothing else

def test_importing_the_mixins_loads_no_gui_submission_or_workflow():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = ("import json, sys\n"
            "import mace.codes.crystal.site, mace.codes.crystal.schema\n"
            "print(json.dumps({'modules': sorted(sys.modules), 'path': sys.path}))\n")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=TIMEOUT,
                          env=env, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    loaded = set(out["modules"])
    for name in ("mace.gui", "mace.gui.setup", "mace.submission", "mace.submission.site",
                 "mace.submission.local_run", "mace.workflow", "mace.workflow.spec", "d12_constants",
                 "mace.codes.base"):
        assert name not in loaded, name
    assert not [m for m in loaded if m.startswith(("mace.gui.", "mace.submission.", "mace.workflow."))]
    assert not [p for p in out["path"] if os.path.basename(p.rstrip("/")) in ("Crystal_d12", "Crystal_d3")]


# ---------------------------------------------------------------- 7: at INT (CrystalBackend and mace.codes.schema)

def _merged():
    return all(importlib.util.find_spec(n) is not None for n in ("mace.codes.crystal.backend", "mace.codes.schema"))


at_int = pytest.mark.skipif(not _merged(), reason="needs mace.codes.crystal.backend (P2-D1) and mace.codes.schema "
                                                  "(P2-F): runs at INT-W6")

# every name of mace.codes.schema that takes a selection (P2-F, CODES §10 and the 2026-10-29 note)
SELECTION_NAMES = ("specs_for", "resolve_default", "validate", "validate_with_origins", "ask", "to_form_json",
                   "to_mcp_schema")


@at_int
def test_crystal_is_a_legacy_schema_code():
    from mace import codes
    from mace.core.selection import PartialSelection
    from mace.workflow.common.constants import SETUP_CALC_GROUPS
    backend = codes.get("crystal")
    assert backend.capabilities.schema == "legacy"
    assert backend.capabilities.setup_groups == SETUP_CALC_GROUPS
    assert backend.option_specs(PartialSelection(code="crystal", calc_type="OPT")) == ()


@at_int
def test_crystal_setup_schema_through_the_registry(tmp_path):
    from mace import codes
    assert _item_10_digest(codes.get("crystal").setup_schema("opt2d12"), tmp_path) == _item_10_golden()


def _call_with_selection(fn, selection):
    """Call ``fn`` with ``selection`` and placeholder values for its other required parameters."""
    filler = {"code": "crystal", "specs": (), "values": {}, "label": "CRYSTAL", "spec": None}
    args, kwargs = [], {}
    for p in inspect.signature(fn).parameters.values():
        if p.name == "selection":
            value = selection
        elif p.default is not inspect.Parameter.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        else:
            value = filler.get(p.name)
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and not kwargs:
            args.append(value)
        else:
            kwargs[p.name] = value
    return fn(*args, **kwargs)


@at_int
def test_every_selection_taking_generator_refuses_crystal():
    from mace.codes import schema as S
    from mace.core.selection import PartialSelection
    taking = {n for n in dir(S) if not n.startswith("_") and inspect.isfunction(getattr(S, n))
              and getattr(S, n).__module__ == S.__name__
              and "selection" in inspect.signature(getattr(S, n)).parameters}
    assert set(SELECTION_NAMES) <= taking
    sel = PartialSelection(code="crystal", calc_type="OPT")
    for name in sorted(taking):
        with pytest.raises(S.LegacySchemaError):
            _call_with_selection(getattr(S, name), sel)
