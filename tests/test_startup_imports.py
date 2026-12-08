"""Startup-import guard: `mace --help` must not pull in heavy packages.

Runs `python -X importtime mace_cli --help`, rebuilds the import tree from stderr and
asserts it against tests/data/startup_imports.json. Wall time is printed, never asserted.
The import sets of `mace status` and the queue callback are recorded as a report only.
Regenerate the baseline (only alongside the change that adds a module):
    MACE_REGEN_STARTUP_IMPORTS=1 python -m pytest tests/test_startup_imports.py
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE = REPO_ROOT / "tests" / "data" / "startup_imports.json"
REGEN = os.environ.get("MACE_REGEN_STARTUP_IMPORTS") == "1"

DENY = ("ase", "scipy", "phonopy", "plotly", "matplotlib", "torch", "pandas", "pyarrow",
        "rdkit", "pymatgen", "spglib", "seekpath", "xtb", "openmm",
        # the Builder's optional packages and tools (child processes or their own environments only)
        "pormake", "jax", "pyxtal", "pdbfixer", "PeptideBuilder", "Bio", "propka", "pdb2pqr", "icet", "numba",
        "bsym", "mp_api", "mattergen", "networkx")
STDLIB = set(sys.stdlib_module_names)
EXTRA_FIRST_PARTY_DIRS = ("Crystal_d12", "Crystal_d3", "Plotting")
TIMEOUT = 120


def _first_party_extra():
    names = set()
    for d in EXTRA_FIRST_PARTY_DIRS:
        for p in (REPO_ROOT / d).glob("*.py"):
            names.add(p.stem)
    return names


FIRST_PARTY_EXTRA = _first_party_extra()


def classify(name):
    """Class of a module by its top-level name: stdlib, first, third."""
    top = name.split(".")[0]
    if top in STDLIB:
        return "stdlib"
    if (top == "mace" or (REPO_ROOT / "mace" / top).is_dir()
            or (REPO_ROOT / "mace" / (top + ".py")).is_file() or top in FIRST_PARTY_EXTRA):
        return "first"
    return "third"


def parse_importtime(text):
    """Return [(name, level)] in file order from `-X importtime` stderr."""
    entries = []
    for line in text.splitlines():
        if not line.startswith("import time:"):
            continue
        parts = line[len("import time:"):].split("|")
        if len(parts) != 3 or not parts[0].strip().isdigit():
            continue
        raw = parts[2].rstrip("\n")
        stripped = raw.lstrip(" ")
        indent = len(raw) - len(stripped)
        entries.append((stripped.strip(), (indent - 1) // 2 if indent else 0))
    return entries


def with_importers(entries, bare_names):
    """Return [(name, importer)]; importtime prints children before their parent."""
    out = []
    for i, (name, level) in enumerate(entries):
        if level == 0:
            importer = "site" if name in bare_names else "__main__"
        else:
            importer = "?"
            for later, lvl in entries[i + 1:]:
                if lvl == level - 1:
                    importer = later
                    break
        out.append((name, importer))
    return out


def _importer_class(importer):
    if importer == "__main__":
        return "first"
    if importer in ("site", "?"):
        return "other"
    return classify(importer)


def summarize(entries, bare_names):
    pairs = with_importers(entries, bare_names)
    names = [n for n, _ in entries]
    first = sorted({n for n in names if classify(n) == "first"})
    third_all = {n.split(".")[0] for n in names if classify(n) == "third"}
    third_direct, stdlib_direct = set(), set()
    for name, importer in pairs:
        top = name.split(".")[0]
        if _importer_class(importer) != "first":
            continue
        if classify(name) == "third":
            third_direct.add(top)
        elif classify(name) == "stdlib":
            stdlib_direct.add(top)
    return {
        "first_party": first,
        "third_party_direct": sorted(third_direct),
        "third_party_transitive": sorted(third_all - third_direct),
        "stdlib_direct": sorted(stdlib_direct),
        "top_level_count": len({n.split(".")[0] for n in names}),
    }


def deny_hits(entries):
    return sorted({n.split(".")[0] for n, _ in entries} & set(DENY))


def make_env(tmp_path, pythonpath=None):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    env.update({
        "HOME": str(home),
        "MACE_SITE_GROUP_CONFIG": "none",
        "MACE_GUI_UPDATE_CHECK": "0",
        "MACE_QUEUE_STATE_DIR": str(tmp_path / "q"),
        "COLORTERM": "truecolor",
    })
    if pythonpath:
        env["PYTHONPATH"] = str(pythonpath)
    return env


def run_importtime(args, cwd, env):
    cwd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-X", "importtime"] + [str(a) for a in args],
                          cwd=str(cwd), env=env, capture_output=True, text=True, timeout=TIMEOUT)
    return proc, parse_importtime(proc.stderr), time.time() - t0


def bare_names():
    proc = subprocess.run([sys.executable, "-X", "importtime", "-c", "pass"],
                          capture_output=True, text=True, timeout=TIMEOUT,
                          env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    return {n for n, _ in parse_importtime(proc.stderr)}


def bare_hash(names):
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def load_baseline():
    return json.loads(BASELINE.read_text())


def save_baseline(data):
    BASELINE.parent.mkdir(exist_ok=True)
    BASELINE.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


@pytest.fixture(scope="module")
def bare():
    return bare_names()


@pytest.fixture(scope="module")
def help_run(tmp_path_factory, bare):
    tmp = tmp_path_factory.mktemp("startup_help")
    proc, entries, secs = run_importtime([REPO_ROOT / "mace_cli", "--help"], tmp / "cwd",
                                         make_env(tmp))
    assert proc.returncode == 0, proc.stderr[-2000:]
    summary = summarize(entries, bare)
    print("\n[startup] mace --help: %d import entries, %d top-level names, %.2fs (not asserted)"
          % (len(entries), summary["top_level_count"], secs))
    if REGEN:
        old = load_baseline() if BASELINE.exists() else {}
        save_baseline({"schema": 1, "python": "%d.%d" % sys.version_info[:2],
                       "bare_sha256": bare_hash(bare), "help": summary,
                       "reports": old.get("reports", {})})
    return entries, summary


def test_importtime_parser():
    text = (
        "import time: self [us] | cumulative | imported package\n"
        "import time:       10 |         10 |   _io\n"
        "import time:       10 |         20 | os\n"
        "import time:        5 |          5 |       attr\n"
        "import time:        5 |         15 |     rich.pretty\n"
        "import time:        5 |         25 |   rich.console\n"
        "import time:        5 |         30 | rich\n"
        "import time:        5 |         30 | mace\n"
        "noise line\n"
    )
    entries = parse_importtime(text)
    assert entries == [("_io", 1), ("os", 0), ("attr", 3), ("rich.pretty", 2),
                       ("rich.console", 1), ("rich", 0), ("mace", 0)]
    imp = dict(with_importers(entries, {"os", "_io"}))
    assert imp["os"] == "site"
    assert imp["_io"] == "os"
    assert imp["attr"] == "rich.pretty"
    assert imp["rich.pretty"] == "rich.console"
    assert imp["rich.console"] == "rich"
    assert imp["rich"] == "__main__" and imp["mace"] == "__main__"


def test_classify():
    assert classify("queue") == "stdlib"
    assert classify("mace.utils.ui") == "first"
    assert classify("utils.banner") == "first"
    assert classify("rich.console") == "third"


def test_help_imports_no_denied_package(help_run):
    entries, _ = help_run
    assert deny_hits(entries) == [], "mace --help imports deny-listed packages: %s" % deny_hits(entries)


def test_help_first_party_modules_in_baseline(help_run):
    _, summary = help_run
    base = load_baseline()["help"]["first_party"]
    new = sorted(set(summary["first_party"]) - set(base))
    gone = sorted(set(base) - set(summary["first_party"]))
    if gone:
        print("[startup] first-party modules no longer imported: %s" % gone)
    assert not new, ("mace --help imports modules not in the baseline: %s; regenerate with "
                     "MACE_REGEN_STARTUP_IMPORTS=1 if intended" % new)


def test_help_direct_third_party_in_baseline(help_run):
    _, summary = help_run
    base = load_baseline()["help"]["third_party_direct"]
    new = sorted(set(summary["third_party_direct"]) - set(base))
    gone = sorted(set(base) - set(summary["third_party_direct"]))
    if gone:
        print("[startup] third-party packages no longer imported directly: %s" % gone)
    print("[startup] transitive third-party (recorded, not asserted): %s"
          % summary["third_party_transitive"])
    assert not new, ("mace --help imports third-party packages not in the baseline: %s" % new)


def test_help_direct_stdlib_in_baseline(help_run, bare):
    _, summary = help_run
    base = load_baseline()
    here = "%d.%d" % sys.version_info[:2]
    if base["python"] != here or base["bare_sha256"] != bare_hash(bare):
        pytest.skip("stdlib set is only comparable in the baseline's environment (python %s, "
                    "bare interpreter hash %s...); this is python %s hash %s..."
                    % (base["python"], base["bare_sha256"][:8], here, bare_hash(bare)[:8]))
    new = sorted(set(summary["stdlib_direct"]) - set(base["help"]["stdlib_direct"]))
    assert not new, "mace --help imports stdlib modules not in the baseline: %s" % new


def test_report_status_and_callback(tmp_path, bare):
    reports = {}
    runs = {
        "status": ([REPO_ROOT / "mace_cli", "status"], tmp_path / "st", make_env(tmp_path)),
        # the job scripts export PYTHONPATH=$MACE_SUBMIT_HOME before running manager.py
        "callback": ([REPO_ROOT / "mace" / "queue" / "manager.py", "--callback-mode", "completion"],
                     tmp_path / "cb", make_env(tmp_path, pythonpath=REPO_ROOT)),
    }
    for key, (args, cwd, env) in runs.items():
        proc, entries, secs = run_importtime(args, cwd, env)
        assert proc.returncode == 0, "%s rc=%s\n%s" % (key, proc.returncode, proc.stderr[-2000:])
        summary = summarize(entries, bare)
        reports[key] = {
            "entries": len(entries),
            "rc": proc.returncode,
            "deny_hits": deny_hits(entries),
            "third_party_top_level": sorted(set(summary["third_party_direct"])
                                            | set(summary["third_party_transitive"])),
        }
        print("\n[startup] %s: rc=%d, %d import entries, deny hits %s, %.2fs (not asserted)"
              % (key, proc.returncode, len(entries), reports[key]["deny_hits"], secs))
    if REGEN:
        data = load_baseline()
        data["reports"] = reports
        save_baseline(data)


# CODES §1 L6: the moved CRYSTAL engine (P3, P3M) keeps its unchanged bodies (numpy, mace.utils.*) and is
# excluded by name, never by globbing; the import-order test and P0 item 14 cover it instead.
EXCLUDED_ENGINE_PACKAGES = ("mace.codes.crystal.d12", "mace.codes.crystal.d3", "mace.codes.crystal.recovery")
EXCLUDED_ENGINE_MODULES = (
    "mace.codes.crystal.properties.extractor", "mace.codes.crystal.properties.fermi_level",
    "mace.codes.crystal.properties.transport_mesh", "mace.codes.crystal.properties.dat_file_processor",
    "mace.codes.crystal.detect", "mace.codes.crystal.classify", "mace.codes.crystal.facts",
    "mace.codes.crystal.settings_extractor", "mace.codes.crystal.formula_extractor",
)
# what a mace.codes module may import besides mace.core and mace.methods
CODES_ALLOWED = ("mace.codes", "mace.codes.base", "mace.codes.schema", "mace.codes.handoff")


def _within(name, package):
    return name == package or name.startswith(package + ".")


def _excluded(module):
    return module in EXCLUDED_ENGINE_MODULES or any(_within(module, p) for p in EXCLUDED_ENGINE_PACKAGES)


def _allowed_first_party(module, name):
    """Whether guarded ``module`` may load first-party ``name`` (beyond the stdlib and what ``import
    mace`` loads). Every guarded module: its own parents, ``mace.core.*`` and ``mace.constants``.
    ``mace.methods*`` also: the ``mace.core`` package and ``mace.methods*``. ``mace.codes*`` also: the
    ``mace.core`` package, ``CODES_ALLOWED`` and ``mace.methods*``. A module of a code package
    (``mace.codes.<code>.<module>``) also: the guarded modules of its own code package, which this test
    checks in their own subprocess."""
    parts = module.split(".")
    if name in {".".join(parts[:i]) for i in range(1, len(parts) + 1)}:
        return True
    if name.startswith("mace.core.") or name == "mace.constants":  # mace.constants: zero-import literal module, CORE §6 U1
        return True
    if _within(module, "mace.core"):
        return False
    if name == "mace.core":            # the package of the mace.core.* modules (import mace does not load it)
        return _within(module, "mace.methods") or _within(module, "mace.codes")
    if _within(module, "mace.methods"):
        return _within(name, "mace.methods")
    if _within(module, "mace.codes"):
        mine, theirs = module.split("."), name.split(".")
        if len(mine) >= 4 and len(theirs) >= 4 and mine[2] == theirs[2] and theirs[:2] == ["mace", "codes"] \
                and not _excluded(name):
            return True
        return name in CODES_ALLOWED or _within(name, "mace.methods")
    return False


def _guarded_modules():
    found = []
    for pkg in ("core", "codes", "methods"):
        root = REPO_ROOT / "mace" / pkg
        if root.is_dir():
            for p in sorted(root.rglob("*.py")):
                rel = p.relative_to(REPO_ROOT).with_suffix("")
                parts = list(rel.parts)
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                found.append(".".join(parts))
    return found or [None]


@pytest.mark.parametrize("module", _guarded_modules())
def test_core_codes_methods_import_alone(module, bare):
    if module is None:
        pytest.skip("no module yet (mace/core, mace/codes, mace/methods)")
    if _excluded(module):
        pytest.skip("moved CRYSTAL engine module: covered by test_codes_import_order.py, P0 item 14 (L6) and "
                    "test_moved_engine_imports_without_the_old_folders")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    base = subprocess.run([sys.executable, "-X", "importtime", "-c", "import mace"],
                          capture_output=True, text=True, timeout=TIMEOUT, env=env, cwd=str(REPO_ROOT))
    allowed = {n for n, _ in parse_importtime(base.stderr)} | bare
    proc = subprocess.run([sys.executable, "-X", "importtime", "-c", "import %s, sys; print('\\n'.join(sys.modules))" % module],
                          capture_output=True, text=True, timeout=TIMEOUT, env=env, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr[-2000:]
    # Only names left in sys.modules count: 3.11's copy.py tries `from org.python.core import ...`, which
    # -X importtime logs although the import failed.
    loaded = set(proc.stdout.split())
    bad = []
    for name, _ in parse_importtime(proc.stderr):
        if name not in loaded:
            continue
        if classify(name) == "stdlib" or name in allowed or _allowed_first_party(module, name):
            continue
        bad.append(name)
    assert not bad, "%s imports beyond what CODES L6 allows: %s" % (module, bad[:20])


# The developer scripts kept in the package's data folders: not import targets (P3M-B, W20).
NOT_IMPORT_TARGETS = ("mace/codes/crystal/d12/Ghosts/create_d12_w-ghosts.py",
                      "mace/codes/crystal/d12/Ghosts/manual_create_d12_w-ghosts.py",
                      "mace/codes/crystal/d12/basis_sets/build_library.py",
                      "mace/codes/crystal/d12/basis_sets/fetch_unito.py")


def test_moved_engine_imports_without_the_old_folders(tmp_path):
    """REV-W16 nit 9 (P3M-B, W20): every module of mace.codes.crystal.d12/.d3 imports in one child whose
    sys.path is the interpreter's own with the repository root first and no Crystal_d12/Crystal_d3 entry, and
    afterwards no stand-in stem, Crystal_d12.*/Crystal_d3.* name or old folder appears. A module whose import
    fails on a package of requirements-optional.txt is skipped by name; any other failure fails."""
    modules = []
    for pkg in ("d12", "d3"):
        for p in sorted((REPO_ROOT / "mace" / "codes" / "crystal" / pkg).rglob("*.py")):
            rel = p.relative_to(REPO_ROOT)
            if "__pycache__" in rel.parts or rel.as_posix() in NOT_IMPORT_TARGETS:
                continue
            parts = list(rel.with_suffix("").parts)
            modules.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    stems = sorted(p.stem for d in ("Crystal_d12", "Crystal_d3") for p in (REPO_ROOT / d).glob("*.py")
                   if p.stem != "_mace_path")
    optional = set()
    for line in (REPO_ROOT / "requirements-optional.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            for sep in ";[=<>~! ":
                line = line.split(sep)[0]
            optional.add(line.strip().lower().replace("-", "_"))
    code = r"""
import importlib, json, sys
root, modules, stems, optional = sys.argv[1], json.loads(sys.argv[2]), set(json.loads(sys.argv[3])), set(json.loads(sys.argv[4]))
old = ("Crystal_d12", "Crystal_d3")
sys.path[:] = [root] + [p for p in sys.path if p not in ("", ".", root) and not p.rstrip("/").endswith(old)]
done, skipped, failed = [], {}, {}
for name in modules:
    try:
        importlib.import_module(name)
        done.append(name)
    except ModuleNotFoundError as exc:
        top = (exc.name or "").split(".")[0]
        (skipped if top.lower().replace("-", "_") in optional else failed)[name] = top or repr(exc)
    except Exception as exc:
        failed[name] = repr(exc)
leaks = sorted(m for m in sys.modules if m.split(".")[0] in stems or m.split(".")[0] in old)
paths = [p for p in sys.path if p.rstrip("/").endswith(old)]
print(json.dumps({"done": done, "skipped": skipped, "failed": failed, "leaks": leaks, "paths": paths}))
"""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    env["MACE_SITE_CONFIG"] = str(tmp_path / "site.toml")
    env["MPLBACKEND"] = "Agg"
    proc = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT), json.dumps(modules), json.dumps(stems),
                           json.dumps(sorted(optional))], capture_output=True, text=True, timeout=TIMEOUT * 3,
                          env=env, cwd=str(tmp_path))
    assert proc.returncode == 0, proc.stderr[-3000:]
    rep = json.loads(proc.stdout.strip().splitlines()[-1])
    for name, pkg in sorted(rep["skipped"].items()):
        print("skipped %s: needs the optional package %s" % (name, pkg))
    print("[moved engine] %d of %d modules imported without the old folders" % (len(rep["done"]), len(modules)))
    assert not rep["failed"], rep["failed"]
    assert len(rep["done"]) >= 30, rep
    assert rep["leaks"] == [] and rep["paths"] == [], rep


@pytest.mark.parametrize("module,name,ok", [
    ("mace.codes.qe.backend", "mace.methods.dft", True),
    ("mace.core.selection", "mace.methods.dft", False),
    ("mace.methods.dft", "mace.codes.base", False),
    ("mace.methods.dft", "mace.methods.tiers", True),
    ("mace.methods", "mace.methods.dft", True),
    ("mace.codes.base", "mace.codes", True),
    ("mace.codes.crystal.backend", "mace.codes.schema", True),
    ("mace.codes.crystal.backend", "mace.codes.crystal", True),
    ("mace.codes.qe.backend", "mace.codes.crystal.backend", False),
    ("mace.core.selection", "mace.codes", False),
    ("mace.core.selection", "mace.core.run", True),
    ("mace.core.selection", "mace.core", True),
    # the bare mace.core package: loaded by any mace.core.* import, which mace.codes/mace.methods may make
    ("mace.methods.dft", "mace.core", True),
    ("mace.codes.base", "mace.core", True),
    ("mace.core.selection", "mace.constants", True),
    ("mace.codes.base", "mace.constants", True),
    ("mace.methods.dft", "mace.constants", True),
    ("mace.core.selection", "mace.utils", False),
    ("mace.codes.base", "mace.utils", False),
    ("mace.methods.dft", "mace.utils", False),
    ("mace.codes.base", "mace.calculators.base", False),
    ("mace.codes.base", "mace.constants_extra", False),
    ("mace.codes.crystal.backend", "mace.codes.crystal.read", True),
    ("mace.codes.crystal.backend", "mace.codes.crystal.site", True),
    ("mace.codes.crystal.read", "mace.codes.crystal.schema", True),
    ("mace.codes.crystal.backend", "mace.codes.crystal.d12.x", False),       # an excluded engine module
    ("mace.codes.crystal.backend", "mace.codes.crystal.detect", False),     # an excluded engine module
    ("mace.codes.qe.backend", "mace.codes.crystal.read", False),            # another code
    ("mace.core.x", "mace.codes.crystal.read", False),
    ("mace.methods.dft", "mace.codes.crystal.read", False),
    ("mace.codes.schema", "mace.codes.schema.x", False),                    # mace.codes.schema is no code package
    ("mace.codes.crystal", "mace.codes.crystal.read", False),               # the package itself: three parts
    ("mace.codes.crystal.backend", "mace.codes.crystalx.read", False),      # a prefix, not the package
])
def test_allowed_first_party(module, name, ok):
    assert _allowed_first_party(module, name) is ok


def test_engine_exclusions_are_explicit():
    facades = {"mace.codes.crystal", "mace.codes.crystal.backend", "mace.codes.crystal.read", "mace.codes.crystal.site",
               "mace.codes.crystal.schema", "mace.codes.crystal.calculations", "mace.codes.crystal.properties"}
    entries = EXCLUDED_ENGINE_PACKAGES + EXCLUDED_ENGINE_MODULES
    assert len(set(entries)) == len(entries)
    for e in entries:
        assert e.startswith("mace.codes.crystal.") and e not in facades and "*" not in e
    assert all(not _excluded(f) for f in facades)
    assert _excluded("mace.codes.crystal.d12.NewCifToD12") and _excluded("mace.codes.crystal.recovery")
    assert not _excluded("mace.codes.crystal.d12x") and not _excluded("mace.codes.crystal.properties.other")


def test_baseline_well_formed():
    data = load_baseline()
    assert data["schema"] == 1
    for key in ("first_party", "third_party_direct", "third_party_transitive", "stdlib_direct"):
        lst = data["help"][key]
        assert lst == sorted(lst), key
    asserted = (data["help"]["first_party"] + data["help"]["third_party_direct"]
                + data["help"]["stdlib_direct"])
    assert not {n.split(".")[0] for n in asserted} & set(DENY)
    for rep in data.get("reports", {}).values():
        assert rep["rc"] == 0
