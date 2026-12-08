"""Golden item 8: the material id each of the four naming rules gives a file name.

One case per corpus folder (ids) and one for the example suite. A case lists
the names (files whose suffix is .out, .d12, .d3 or .cif; the suite's .xz
dropped), sorted, and records [name, canonical, planner, engine, stem] per
name, plus how often each pair of rules disagrees (summary.json).

    canonical  mace.database.materials.create_material_id_from_file
    planner    WorkflowPlanner.create_clean_material_id (does not use self)
    engine     WorkflowEngine.extract_core_material_name (does not use self)
    stem       Path(name).stem, the fallback of workflow/status.py:250-251 and
               gui/workflow_build.py:155-160 when the import fails

The rules are pure functions of the name: nothing here depends on a folder,
a work path or an order (the listings are sorted by str). An exception from a
rule is recorded as "!ExcType: message" instead of an id.
"""
import os
import shutil
from itertools import combinations
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path

ITEM = 8
TITLE = "material ids: the four naming rules"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 120
CORPUS = True

CORPUS_DIRS = ("BAND", "CIFs", "DOSS", "ECH3POT3", "FAILED_QA", "FREQ", "OPT", "SP", "TRANSPORT")
SUFFIXES = (".out", ".d12", ".d3", ".cif")
RULES = ("canonical", "planner", "engine", "stem")
SUITE = Path("examples") / "suite"


def _wanted(name):
    return name.endswith(SUFFIXES)


def _suite_names(repo):
    import json
    names = set()
    # a recipe section (the Builder's examples) is not walked: tests/test_bld_recipes_e2e.py rebuilds it (PB-T1)
    skip = tuple(s["folder"] + "/" for s in json.loads((repo / SUITE / "MANIFEST.json").read_text(encoding="utf-8"))
                 .get("sections", {}).values() if s.get("kind") == "recipes")
    for p in (repo / SUITE).rglob("*"):
        if p.is_file() and not p.relative_to(repo / SUITE).as_posix().startswith(skip):
            n = p.name[:-3] if p.name.endswith(".xz") else p.name
            if _wanted(n):
                names.add(n)
    return sorted(names, key=str)


def cases(ctx):
    out = [Case(case_id_from_path("suite", "ids"), "repo", {"suite": True})]
    if ctx.corpus is not None:
        for folder in CORPUS_DIRS:
            if (ctx.corpus / folder).is_dir():
                out.append(Case(case_id_from_path(folder, "ids"), "corpus", {"folder": folder}))
    return out


def _require_read_only(corpus):
    if os.statvfs(str(corpus)).f_flag & os.ST_RDONLY:
        return
    if shutil.which("bwrap"):
        raise RuntimeError("test/ is writable: start corpus runs under `bwrap --dev-bind / / --ro-bind "
                           "<repo>/test <repo>/test --`")


def _rules():
    from mace.database.materials import create_material_id_from_file
    from mace.workflow.engine import WorkflowEngine
    from mace.workflow.planner import WorkflowPlanner
    return {
        "canonical": lambda n: create_material_id_from_file(n),
        "planner": lambda n: WorkflowPlanner.create_clean_material_id(None, Path(n)),
        "engine": lambda n: WorkflowEngine.extract_core_material_name(None, n),
        "stem": lambda n: Path(n).stem,
    }


def _call(fn, name):
    try:
        value = fn(name)
    except Exception as exc:
        return "!%s: %s" % (type(exc).__name__, exc)
    if not isinstance(value, str):
        raise TypeError("a naming rule returned %r for %r" % (type(value).__name__, name))
    return value


def produce(case, ctx):
    if case.source == "corpus":
        _require_read_only(ctx.corpus)
        folder = ctx.corpus / case.params["folder"]
        names = sorted((n for n in os.listdir(str(folder)) if _wanted(n) and (folder / n).is_file()), key=str)
    else:
        names = _suite_names(ctx.repo)
    rules = _rules()
    rows = [[n] + [_call(rules[r], n) for r in RULES] for n in names]
    summary = {"names": len(rows)}
    for a, b in combinations(range(len(RULES)), 2):
        summary["%s_vs_%s" % (RULES[a], RULES[b])] = sum(1 for r in rows if r[1 + a] != r[1 + b])
    summary["errors"] = sum(1 for r in rows for v in r[1:] if v.startswith("!"))
    return {"ids.json": rows, "summary.json": summary}
