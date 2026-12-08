"""Adapters for tests/data/listed_changes/P4-ids.json: the three material-id naming rules.

Each takes a file name (the pin case's text) and returns the id the rule gives it, called the way
golden item 8 calls them (tests/corpus_golden/item_08.py): the planner and engine rules do not use
`self`, so they are called on the class with None.
"""
from pathlib import Path


def canonical_id(name):
    from mace.database.materials import create_material_id_from_file
    return create_material_id_from_file(name)


def planner_id(name):
    from mace.workflow.planner import WorkflowPlanner
    return WorkflowPlanner.create_clean_material_id(None, Path(name))


def engine_id(name):
    from mace.workflow.engine import WorkflowEngine
    return WorkflowEngine.extract_core_material_name(None, name)
