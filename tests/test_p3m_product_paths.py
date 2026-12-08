"""P3M-B (W20): MACE's own code imports the CRYSTAL deck generators from mace.codes.crystal.d12/.d3 and puts
no old folder (Crystal_d12/, Crystal_d3/) on sys.path.

The suite's conftest puts both old folders on sys.path for the whole session (their stand-ins stay until after
MACE 1.2.0), so an import that still needs a folder passes in-process. These tests run each check in a child
started without them: the product modules the sweep edited, the guarded imports whose broad ``except`` would
otherwise fall back silently, and the five ``mace_cli`` passthroughs. Rule 7 of
tests/test_no_cross_contamination.py is the static half.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OLD = ("Crystal_d12", "Crystal_d3")

# The product modules of P3M-B's sweep table ($E/table.tsv, built from the codemod's dry run at c6fbd8d4):
# every importable module with a rewritten import or a deleted sys.path line (mace_cli is the third test).
REWRITTEN = (
    "Plotting.ipBANDS_V2", "mace.builder.cell", "mace.codes.crystal.backend", "mace.codes.crystal.capabilities",
    "mace.codes.crystal.properties.transport_mesh", "mace.codes.crystal.read", "mace.codes.handoff",
    "mace.defects.deck_edit", "mace.elastic.views", "mace.gui.batch", "mace.gui.decks", "mace.gui.mechanics_routes",
    "mace.gui.outindex", "mace.gui.results", "mace.gui.runinfo", "mace.gui.server", "mace.gui.setup",
    "mace.gui.structures", "mace.gui.workflow_build", "mace.methods.dft", "mace.phonopy_bridge.collect",
    "mace.phonopy_bridge.parent", "mace.plotting.handlers.bz", "mace.plotting.plotly_bands",
    "mace.preopt.structure_util", "mace.properties.band.bz", "mace.recovery.opt_restart", "mace.run_mace",
    "mace.submission.resources_suggest", "mace.utils.doss_reach", "mace.workflow.dummy_file_creator",
    "mace.workflow.executor", "mace.workflow.plan_functionals", "mace.workflow.planner", "mace.workflow.spec",
)

# The child's preamble: the repository root first, no old folder, nothing from the parent's sys.path.
PREAMBLE = r'''
import json, sys
ROOT = %(root)r
sys.path[:] = [ROOT] + [p for p in sys.path if p not in ("", ".", ROOT) and not p.rstrip("/").endswith(%(old)r)]
STEMS = set(%(stems)r)
def leaks():
    paths = [p for p in sys.path if p.rstrip("/").endswith(%(old)r)]
    names = sorted(m for m in sys.modules if m.split(".")[0] in STEMS or m.split(".")[0] in %(old)r)
    return {"paths": paths, "modules": names}
'''


def _stems():
    """The moved modules' bare names, read from the stand-ins (never typed)."""
    return sorted(p.stem for d in OLD for p in (REPO_ROOT / d).glob("*.py") if p.stem != "_mace_path")


def _optional():
    names = set()
    for line in (REPO_ROOT / "requirements-optional.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            names.add(line.split(";")[0].split("[")[0].split("=")[0].split("<")[0].split(">")[0].split("~")[0]
                      .split("!")[0].strip().lower().replace("-", "_"))
    return sorted(names)


def _env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    env.update(extra)
    return env


def _child(code, tmp_path, timeout=600):
    pre = PREAMBLE % {"root": str(REPO_ROOT), "old": OLD, "stems": _stems()}
    res = subprocess.run([sys.executable, "-c", pre + code], cwd=str(REPO_ROOT), env=_env(tmp_path),
                         capture_output=True, text=True, timeout=timeout)
    assert res.returncode == 0, res.stderr[-4000:]
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_product_modules_import_without_the_old_folders(tmp_path):
    code = r'''
import importlib
OPTIONAL = set(%r)
done, skipped, failed = [], {}, {}
for name in %r:
    try:
        importlib.import_module(name)
        done.append(name)
    except ModuleNotFoundError as exc:
        top = (exc.name or "").split(".")[0]
        if top.lower().replace("-", "_") in OPTIONAL:
            skipped[name] = top
        else:
            failed[name] = repr(exc)
    except Exception as exc:
        failed[name] = repr(exc)
print(json.dumps({"done": done, "skipped": skipped, "failed": failed, **leaks()}))
''' % (_optional(), REWRITTEN)
    rep = _child(code, tmp_path)
    for name, pkg in sorted(rep["skipped"].items()):
        print("skipped %s: needs the optional package %s" % (name, pkg))
    print("imported %d of %d product modules without the old folders" % (len(rep["done"]), len(REWRITTEN)))
    assert not rep["failed"], rep["failed"]
    assert len(rep["done"]) + len(rep["skipped"]) == len(REWRITTEN)
    assert rep["paths"] == [], "an old folder went onto sys.path: %s" % rep["paths"]
    assert rep["modules"] == [], "a module was imported by its old bare name: %s" % rep["modules"]


# The guarded rows of the sweep: imports inside a `try` whose broad `except` would hide a missed rewrite
# behind a fallback value. Each probe calls the function behind the import and compares it with the value
# read from the package module itself. Not probed (named here): executor's basis-info block (inside the
# job-folder method, needs a run), elastic.views.deck_block (an ELASTCON deck) and phonopy_bridge.parent's
# charge check (a ParentDeck); rule 7 and the first test cover their import lines.
PROBES = r'''
from pathlib import Path
from mace.codes.crystal.d12 import d12_constants as C, d12_parsers as P, basis_library as BL, d12_config as CF
from mace.codes.crystal.d3 import d3_band_path as KP
out = {}
def probe(name, fn):
    try:
        out[name] = fn()
    except ModuleNotFoundError as exc:
        out[name] = "skip: needs %s" % exc.name
    except Exception as exc:
        out[name] = "error: %r" % exc
def server():
    from mace.gui import server as S
    S._MACE_DEFAULTS = None
    d = S.mace_defaults()
    name = next(k for k in vars(C) if k.endswith("_FUNCTIONAL_FALLBACK"))
    return [d["functional"] == getattr(C, name), d["source"].get("functional", "").split(":")[0],
            d["basis_set"] == CF.get_default_d12_configs()["standard_dft_opt"].get("basis_set")]
def planner():
    from mace.workflow import planner as W
    return W.D12_CONSTANTS_AVAILABLE is True and W.FREQ_TEMPLATES is C.FREQ_TEMPLATES
def capabilities():
    from mace.codes.crystal import capabilities as K
    cats = C.FUNCTIONAL_CATEGORIES
    want = (tuple(n for cat, info in cats.items() if cat != "HF" for n in info["functionals"]),
            tuple(cats["HF"]["functionals"]))
    return K._methods() == want
def plan_functionals():
    from mace.workflow import plan_functionals as F
    return F.normalize_functional is C.normalize_functional and F.LEGACY_SPELLINGS is C.LEGACY_FUNCTIONAL_SPELLINGS
def dummy_file_creator():
    from mace.workflow import dummy_file_creator as Dm
    return Dm.CrystalInputParser is P.CrystalInputParser and Dm.FUNCTIONAL_CATEGORIES is C.FUNCTIONAL_CATEGORIES
def setup_band_path():
    from mace.gui import setup as G
    return G._band_path_module() is KP
def executor_basis():
    from mace.workflow import executor as X
    fam = sorted(BL.FAMILY_LABELS)[0]
    return X._basis_path_exists(fam) is True and BL.path_exists(fam) is True
def resources_library():
    from mace.submission import resources_suggest as R
    fam = sorted(BL.FAMILY_LABELS)[0]
    return len(R.library_aos(fam)) > 0
def resources_deck():
    from mace.submission import resources_suggest as R
    return R.deck_size(Path(ROOT) / "examples" / "gui" / "outputs" / "Si_sp.d12") is not None
def read_intent():
    from mace.codes.crystal.read import CrystalRead
    it = CrystalRead().intent_from_input(Path(ROOT) / "examples" / "gui" / "outputs" / "Si_sp.d12")
    return it.method is not None
for n, f in [("server", server), ("planner", planner), ("capabilities", capabilities),
             ("plan_functionals", plan_functionals), ("dummy_file_creator", dummy_file_creator),
             ("setup_band_path", setup_band_path), ("executor_basis", executor_basis),
             ("resources_library", resources_library), ("resources_deck", resources_deck),
             ("read_intent", read_intent)]:
    probe(n, f)
print(json.dumps({"probes": out, **leaks()}))
'''

EXPECTED = {
    "server": [True, "mace/codes/crystal/d12/d12_constants.py", True],
    "planner": True, "capabilities": True, "plan_functionals": True, "dummy_file_creator": True,
    "setup_band_path": True, "executor_basis": True, "resources_library": True, "resources_deck": True,
    "read_intent": True,
}


def test_guarded_imports_reach_the_package(tmp_path):
    rep = _child(PROBES, tmp_path)
    probes = rep["probes"]
    skipped = {k: v for k, v in probes.items() if isinstance(v, str) and v.startswith("skip: ")}
    for k, v in sorted(skipped.items()):
        print("probe %s %s" % (k, v))
    got = {k: v for k, v in probes.items() if k not in skipped}
    assert got == {k: v for k, v in EXPECTED.items() if k not in skipped}
    assert len(skipped) <= 3, skipped
    assert rep["paths"] == [], rep["paths"]
    assert rep["modules"] == [], rep["modules"]


PASSTHROUGHS = ("convert", "opt2d12", "opt2d3", "opt2cif", "ions")


def test_cli_passthroughs_run_without_the_old_folders(tmp_path):
    env = _env(tmp_path)
    for command in PASSTHROUGHS:
        res = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), command, "--help"], cwd=str(tmp_path),
                             env=env, capture_output=True, text=True, timeout=300)
        assert res.returncode == 0, (command, res.stderr[-3000:])
        assert any(line.startswith("Usage: mace %s" % command) for line in res.stdout.splitlines()), (
            command, res.stdout[:2000])
        # the same run in a child whose atexit hook reports sys.path and the old bare names it imported
        code = (PREAMBLE % {"root": str(REPO_ROOT), "old": OLD, "stems": _stems()} + r'''
import atexit, os, runpy
atexit.register(lambda: os.write(1, ("\nLEAKS " + json.dumps(leaks()) + "\n").encode()))
sys.argv = [%r, %r, "--help"]
runpy.run_path(%r, run_name="__main__")
''' % (str(REPO_ROOT / "mace_cli"), command, str(REPO_ROOT / "mace_cli")))
        res = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env, capture_output=True,
                             text=True, timeout=300)
        assert res.returncode == 0, (command, res.stderr[-3000:])
        leak = json.loads(next(line for line in res.stdout.splitlines() if line.startswith("LEAKS "))[6:])
        assert leak == {"paths": [], "modules": []}, (command, leak)
