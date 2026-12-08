"""P4-D: the material-id stragglers go through mace.core.identity, with equal ids.

`status._material_ids` and `workflow_build._material_id` call the canonical rule
(`mace.database.materials.create_material_id_from_file`) through
`mace.core.identity.material_id_from_file`, which imports and calls that same function; their
fallback to `Path(name).stem` when the rule fails stays. The two rules that differ from the canonical
one (`WorkflowPlanner.create_clean_material_id`, `WorkflowEngine.extract_core_material_name`) are kept
(gate I, eleventh round (c): both rules stay, their callers were fixed): the source of each is pinned.
"""
import hashlib
import inspect
import os
from pathlib import Path

import pytest

from helpers import CORPUS, REPO_ROOT

import mace.core.identity as identity
from mace.database.materials import create_material_id_from_file
from mace.gui import workflow_build
from mace.workflow import status

SUFFIXES = (".out", ".d12", ".d3", ".cif")
CORPUS_DIRS = ("BAND", "CIFs", "DOSS", "ECH3POT3", "FAILED_QA", "FREQ", "OPT", "SP", "TRANSPORT")

# The planner rule recorded at the W10 base c2060029 (P4-D step 0), the engine rule's source at the
# W11 base a5c55bbe (P4-D2 step 0). Gate I (c) keeps both: a change here goes to Marcus.
ENGINE_RULE_SHA256 = "ef41d3ff53e25c39040b0754c326dccdcdfb8ba29e51ae3ac51c16ed8b47b1b2"
PLANNER_RULE_SHA256 = "f6d6dd8a47aa979cc41a723245f703589ad29312f5a69fc1ce1b3880ee7679e9"


def _suite_names():
    """The example suite's names as golden item 8 lists them (a trailing .xz dropped)."""
    names = set()
    for p in (REPO_ROOT / "examples" / "suite").rglob("*"):
        if p.is_file():
            n = p.name[:-3] if p.name.endswith(".xz") else p.name
            if n.endswith(SUFFIXES):
                names.add(n)
    return sorted(names)


def _corpus_names():
    names = set()
    for folder in CORPUS_DIRS:
        d = CORPUS / folder
        if d.is_dir():
            names.update(n for n in os.listdir(d) if n.endswith(SUFFIXES) and (d / n).is_file())
    return sorted(names)


def _names_or_skip(which):
    names = _suite_names() if which == "suite" else _corpus_names()
    if not names:
        pytest.skip("no %s names here (the test/ corpus is gitignored)" % which)
    return names


def _spy(monkeypatch):
    calls = []
    real = identity.material_id_from_file

    def spy(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(identity, "material_id_from_file", spy)
    return calls


@pytest.mark.parametrize("which", ["suite", "corpus"])
def test_status_ids_equal_the_canonical_rule(which, monkeypatch):
    names = _names_or_skip(which)
    calls = _spy(monkeypatch)
    for n in names:
        kind = "cif" if n.endswith(".cif") else "d12"
        assert status._material_ids({"input_files": {kind: [n]}}) == [create_material_id_from_file(n)], n
    assert calls == names
    expected = []
    for n in names:
        mid = create_material_id_from_file(n)
        if mid not in expected:
            expected.append(mid)
    assert status._material_ids({"input_files": {"d12": names}}) == expected


@pytest.mark.parametrize("which", ["suite", "corpus"])
def test_workflow_build_ids_equal_the_canonical_rule(which, monkeypatch):
    names = _names_or_skip(which)
    calls = _spy(monkeypatch)
    for n in names:
        assert workflow_build._material_id(Path("/some/folder") / n) == create_material_id_from_file(n), n
    assert [Path(c).name for c in calls] == names


def test_status_reads_cif_then_d12_and_drops_repeats(monkeypatch):
    calls = _spy(monkeypatch)
    plan = {"input_files": {"d12": ["b/diamond_opt.d12", "graphene_opt.d12"],
                            "cif": ["a/diamond.cif"]}}
    assert status._material_ids(plan) == ["diamond", "graphene"]
    assert calls == ["a/diamond.cif", "b/diamond_opt.d12", "graphene_opt.d12"]
    assert status._material_ids({}) == []
    assert status._material_ids({"input_files": None}) == []


def test_fallback_is_the_stem_when_the_rule_fails(monkeypatch):
    def boom(path):
        raise RuntimeError("the id helper failed")

    monkeypatch.setattr(identity, "material_id_from_file", boom)
    plan = {"input_files": {"d12": ["x/diamond_opt.d12", "diamond_opt.d12", "graphene_sp.d12"]}}
    assert status._material_ids(plan) == ["diamond_opt", "graphene_sp"]
    assert workflow_build._material_id(Path("x/diamond_opt.d12")) == "diamond_opt"


def test_both_naming_rules_kept_after_gate_i():
    from mace.workflow.engine import WorkflowEngine
    from mace.workflow.planner import WorkflowPlanner
    src = inspect.getsource(WorkflowEngine.extract_core_material_name)
    assert hashlib.sha256(src.encode("utf-8")).hexdigest() == ENGINE_RULE_SHA256, (
        "WorkflowEngine.extract_core_material_name changed: gate I (c) keeps it (Marcus)")
    src = inspect.getsource(WorkflowPlanner.create_clean_material_id)
    assert hashlib.sha256(src.encode("utf-8")).hexdigest() == PLANNER_RULE_SHA256, (
        "WorkflowPlanner.create_clean_material_id changed: gate I (c) keeps it (Marcus)")
