"""``mace build`` with an optional package missing or broken, through the real ``mace_cli`` (BUILDER BK80-BK83,
``BUILDER_SCHEDULE.md`` rule 6; the repo law: a missing optional dependency never breaks ``mace`` startup).

How a package is hidden or broken, with no seam in MACE: every child is ``[python, mace_cli, ...]`` with one folder
on its ``PYTHONPATH`` that holds only the ``sitecustomize.py`` below (``BLOCKER``). It puts a finder first in
``sys.meta_path`` that reads two variables: ``MACE_TEST_HIDE`` (comma-separated top-level names: ``find_spec``
raises ``ModuleNotFoundError``, so ``importlib.util.find_spec`` in ``deps._probe`` reports the package absent and an
import fails as for a package that is not installed) and ``MACE_TEST_BREAK`` (names that ``find_spec`` finds, whether
or not they are installed, and whose loader's ``create_module`` raises ``ImportError("broken wheel")``: a broken
wheel, the case ``tests/test_bld_registry.py``'s ``_Blocker`` runs in one process). A ``sitecustomize`` the
interpreter already has is loaded after the finder from the rest of the path, so the child keeps it.

The cases:

1. one package hidden at a time: exactly the kinds that declare it are grayed, with the manifest's reason, and two
   runs print the same bytes (BK83); every other kind's entry equals the baseline with nothing hidden;
2. every Python package hidden and the programs off ``PATH``: ``build list``, ``--all`` and ``--json`` exit 0, every
   kind with a hidden component is grayed with its reason, the text form ends with its count line;
3. the reasons of case 2 are byte-equal across two runs;
4. a broken package refuses ``build run`` of a kind that imports it: exit 2, one refusal line with the reason the
   manifest gives for that package missing (BK82), no traceback; ``RUNS`` lists the rows, and a guard fails when a
   Python component that a registered kind declares has no row; the same rows with the package missing refuse with
   that reason too;
5. ``build list`` in its three forms imports nothing on item 14's deny list, no ``mace.gui`` or ``mace.database``
   module, and no first-party module beyond ``mace --help``'s and what building the manifest itself loads;
6. the blocker itself hides, breaks and leaves other names alone.

Sources of the expected values (V2): the reasons are ``deps.MISSING_PACKAGE`` and ``deps.MISSING_PROGRAM`` filled
with the probe's own fields (``deps.COMPONENTS``); the kinds, their components and titles come from the registry
read in this process; the names hidden are the targets of ``deps.COMPONENTS``, never typed; the exit codes are the
CLI's (``docs/cli.md`` "Exit status" of ``mace build``: 0 done, 2 a refusal); the deny list and the ``--help``
baseline are item 14's (``tests/test_startup_imports.py``, ``tests/data/startup_imports.json``), loaded as
``tests/test_bld_cli_e2e.py`` loads them. Two texts are typed, each with its file:line: the reader's subject
``READER`` and the count line of ``mace build list``.
"""
import collections
import importlib.util
import json
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env
from mace import builder
from mace.builder import deps

_spec = importlib.util.spec_from_file_location("_bld_optdeps_startup_harness",
                                               REPO_ROOT / "tests" / "test_startup_imports.py")
_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_harness)

MGO = REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
PDB = REPO_ROOT / "tests" / "data" / "builder_bio" / "1P9I.pdb"

BLOCKER = '''"""Test-only (tests/test_bld_optional_deps.py): MACE_TEST_HIDE hides, MACE_TEST_BREAK breaks a package."""
import importlib.machinery
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_HIDE = frozenset(n for n in os.environ.get("MACE_TEST_HIDE", "").split(",") if n)
_BREAK = frozenset(n for n in os.environ.get("MACE_TEST_BREAK", "").split(",") if n)


class _BrokenLoader:
    def create_module(self, spec):
        raise ImportError("broken wheel")

    def exec_module(self, module):
        pass


class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.partition(".")[0]
        if top in _HIDE:
            raise ModuleNotFoundError("No module named %r" % fullname, name=fullname)
        if top in _BREAK:
            return importlib.machinery.ModuleSpec(fullname, _BrokenLoader(), is_package=True)
        return None


sys.meta_path.insert(0, _Blocker())


def _load_prior():
    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is not None and spec.loader is not None:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


_load_prior()
'''

PYTHON = tuple(p for p in deps.COMPONENTS.values() if p.kind == "python")
PROGRAMS = tuple(p for p in deps.COMPONENTS.values() if p.kind in ("program", "julia"))

# The reader's own subject: a structure file is read under deps.require("ase", "Reading a structure file")
# (mace/builder/cli.py:130), before the kind runs, so a broken ase refuses there for every kind that takes --input.
READER = "Reading a structure file"

Run = collections.namedtuple("Run", "component kind argv subject needs")
PEPTIDE = ("--peptide-sequence", "GA", "--out", "p.extxyz")
# component: the package broken; kind and its settings; subject: the expected reason's subject (None = the kind's
# title); needs: the other components the run reaches before the broken import (absent here: a skip with its reason).
RUNS = (
    pytest.param(Run("ase", "nano.tube", ("--tube-n", "6", "--out", "t.extxyz"), None, ()),
                 id="ase-nano.tube"),
    pytest.param(Run("ase", "cell.supercell", ("--input", MGO, "--out", "u.cif"), READER, ()),
                 id="ase-reader-cell.supercell"),
    pytest.param(Run("spglib", "cell.standardize", ("--input", MGO, "--out", "s.cif"), None, ("ase",)),
                 id="spglib-cell.standardize"),
    pytest.param(Run("spglib", "cell.symmetrize", ("--input", MGO, "--out", "y.cif"), None, ("ase",)),
                 id="spglib-cell.symmetrize"),
    pytest.param(Run("rdkit", "molecule.from_smiles", ("--smiles-text", "CCO", "--out", "m.extxyz"), None, ("ase",)),
                 id="rdkit-molecule.from_smiles"),
    # the matcher is made before the job is read (mace/builder/screen.py:321-323), so any readable file reaches it
    pytest.param(Run("pymatgen", "screen.dedupe_matcher", ("--matcher-job", MGO, "--out", "d.json"), None, ("ase",)),
                 id="pymatgen-screen.dedupe_matcher"),
    pytest.param(Run("pdbfixer", "bio.repair", ("--input", PDB, "--out", "r.extxyz"), None, ("openmm", "ase")),
                 id="pdbfixer-bio.repair"),
    pytest.param(Run("openmm", "bio.repair", ("--input", PDB, "--out", "r.extxyz"), None, ("pdbfixer", "ase")),
                 id="openmm-bio.repair"),
    pytest.param(Run("pdb2pqr", "bio.protonate", ("--input", PDB, "--out", "p.extxyz"), None, ("propka", "ase")),
                 id="pdb2pqr-bio.protonate"),
    pytest.param(Run("propka", "bio.protonate", ("--input", PDB, "--out", "p.extxyz"), None, ("pdb2pqr", "ase")),
                 id="propka-bio.protonate"),
    pytest.param(Run("biopython", "bio.peptide", PEPTIDE, None, ("peptidebuilder",)), id="biopython-bio.peptide"),
    pytest.param(Run("peptidebuilder", "bio.peptide", PEPTIDE, None, ("biopython",)), id="peptidebuilder-bio.peptide"),
    # the supercell is planned and handed to pymatgen before bsym is imported (mace/builder/enumerate_sites.py substitute)
    pytest.param(Run("bsym", "enumerate.substitute", ("--input", MGO, "--subst-site", "Mg", "--subst-with", "Ca",
                                                      "--subst-fraction", "0.5", "--subst-supercell", "1 0 0 0 1 0 0 0 1",
                                                      "--out", "S"), None, ("pymatgen", "ase")),
                 id="bsym-enumerate.substitute"),
    pytest.param(Run("icet", "enumerate.sqs", ("--input", MGO, "--sqs-composition", "Mg=0.5, Ca=0.5",
                                               "--sqs-supercell", "1 0 0 0 1 0 0 0 1", "--out", "Q"), None, ("ase",)),
                 id="icet-enumerate.sqs"),
    pytest.param(Run("pyxtal", "generate.pyxtal", ("--pyxtal-group", "225", "--pyxtal-species", "Na=4",
                                                   "--pyxtal-species", "Cl=4", "--out", "G"), None, ("pymatgen",)),
                 id="pyxtal-generate.pyxtal"),
    pytest.param(Run("pyxtal", "generate.pyxtal_molecular", ("--molxtal-smiles", "O", "--molxtal-z", "4",
                                                             "--molxtal-group", "14", "--out", "M"), None, ("rdkit",)),
                 id="pyxtal-generate.pyxtal_molecular"),
    # the rows below name a package a second kind also imports: the run must name it as the manifest does
    pytest.param(Run("pymatgen", "generate.pyxtal_molecular", ("--molxtal-smiles", "O", "--molxtal-z", "4",
                                                               "--molxtal-group", "14", "--out", "M"), None, ()),
                 id="pymatgen-generate.pyxtal_molecular"),
    pytest.param(Run("pymatgen", "generate.pyxtal", ("--pyxtal-group", "225", "--pyxtal-species", "Na=4",
                                                     "--pyxtal-species", "Cl=4", "--out", "G"), None, ()),
                 id="pymatgen-generate.pyxtal"),
)
# the same rows with the package missing (MACE_TEST_HIDE): the kind is grayed before it runs, so the manifest's own
# refusal answers and no row is a defect (the marks above are about a broken package's import only)
HIDDEN = tuple(pytest.param(p.values[0], id=p.id) for p in RUNS)


def _package_reason(probe, title):
    return deps.MISSING_PACKAGE.format(kind=title, package=probe.dist, hint=probe.hint)


def _program_reason(probe, title):
    program = probe.target if probe.kind == "program" else "julia"
    return deps.MISSING_PROGRAM.format(kind=title, program=program, hint=probe.hint)


@pytest.fixture(scope="module")
def blocker(tmp_path_factory):
    d = tmp_path_factory.mktemp("bld_blocker")
    (d / "sitecustomize.py").write_text(BLOCKER, encoding="utf-8")
    return d


def _env(tmp, blocker, *, hide=(), broken=(), **extra):
    tmp.mkdir(parents=True, exist_ok=True)
    env = mace_env(tmp, MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                   XDG_CONFIG_HOME=str(tmp / "xdgc"), XDG_DATA_HOME=str(tmp / "xdgd"), PYTHONPATH=str(blocker))
    env.pop("MP_API_KEY", None)
    env.update(MACE_TEST_HIDE=",".join(hide), MACE_TEST_BREAK=",".join(broken), **extra)
    return env


def _mace(tmp, env, *args):
    tmp.mkdir(parents=True, exist_ok=True)
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(tmp),
                          env=env, text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)


def _ok(r):
    assert r.returncode == 0, (r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    assert "Traceback" not in r.stderr, r.stderr[-3000:]
    return r


def _by_id(manifest):
    return {k["id"]: k for k in manifest["kinds"]}


def _component(entry, name):
    return next(c for c in entry["components"] if c["name"] == name)


@pytest.fixture(scope="module")
def baseline(tmp_path_factory, blocker):
    tmp = tmp_path_factory.mktemp("bld_baseline")
    r = _ok(_mace(tmp, _env(tmp, blocker), "build", "list", "--json"))
    return json.loads(r.stdout)


# --- 1. one package hidden at a time ---------------------------------------------------------------------------

@pytest.mark.parametrize("probe", PYTHON, ids=[p.target for p in PYTHON])
def test_build_list_survives_each_hidden_package(tmp_path, blocker, baseline, probe):
    env = _env(tmp_path, blocker, hide=(probe.target,))
    first = _ok(_mace(tmp_path, env, "build", "list", "--json"))
    second = _ok(_mace(tmp_path, env, "build", "list", "--json"))
    assert first.stdout == second.stdout                        # BK83: the reason is stable across runs
    now, before = _by_id(json.loads(first.stdout)), _by_id(baseline)
    assert set(now) == set(before)
    users = {k for k, e in before.items() if any(c["name"] == probe.name for c in e["components"])}
    for kid, entry in now.items():
        if kid not in users:
            assert entry == before[kid], kid                    # only that package's kinds change
            continue
        want = _package_reason(probe, entry["title"])
        assert entry["available"] is False, kid
        assert _component(entry, probe.name) == dict(_component(before[kid], probe.name), ok=False, reason=want)
        reasons = [r["reason"] for r in entry["refusals"]]
        assert want in reasons, (kid, reasons)
        if before[kid]["available"]:
            assert reasons == [want], (kid, reasons)            # its one reason, when nothing else grays it
        for c in entry["components"]:
            if c["name"] != probe.name:
                assert c == _component(before[kid], c["name"]), (kid, c)
        keep = {k: v for k, v in entry.items() if k not in ("available", "refusals", "components")}
        assert keep == {k: v for k, v in before[kid].items() if k not in ("available", "refusals", "components")}


# --- 2, 3. every package hidden --------------------------------------------------------------------------------

def _all_hidden_env(tmp, blocker):
    empty = tmp / "nobin"
    empty.mkdir(parents=True, exist_ok=True)
    return _env(tmp, blocker, hide=tuple(p.target for p in PYTHON), PATH=str(empty))


def test_build_list_survives_every_package_hidden(tmp_path, blocker):
    env = _all_hidden_env(tmp_path, blocker)
    man = json.loads(_ok(_mace(tmp_path, env, "build", "list", "--json")).stdout)
    reasons = {p.name: _package_reason for p in PYTHON}
    reasons.update({p.name: _program_reason for p in PROGRAMS})
    grayed = 0
    for entry in man["kinds"]:
        hit = [c for c in entry["components"] if c["name"] in reasons]
        for c in hit:
            want = reasons[c["name"]](deps.COMPONENTS[c["name"]], entry["title"])
            assert c["ok"] is False and c["reason"] == want, (entry["id"], c)
            assert want in [r["reason"] for r in entry["refusals"]], entry["id"]
        if hit:
            assert entry["available"] is False, entry["id"]
        grayed += not entry["available"]
    assert grayed, "nothing grayed with every package hidden"
    text = _ok(_mace(tmp_path, env, "build", "list")).stdout
    # the count line of mace/builder/cli.py:551-553
    assert text.rstrip("\n").splitlines()[-1].startswith(f"{grayed} kind{'s are' if grayed != 1 else ' is'} not "
                                                         f"available here (use --all): "), text[-500:]
    listed = {line.split()[0] for line in text.splitlines() if line.startswith("  ")}
    every = {line.split()[0]: line for line in _ok(_mace(tmp_path, env, "build", "list", "--all")).stdout.splitlines()
             if line.startswith("  ")}
    for entry in man["kinds"]:
        if not entry["available"]:
            assert entry["id"] not in listed, entry["id"]       # without --all a grayed kind is only counted
            reasons = "; ".join(r["reason"] for r in entry["refusals"])
            assert every[entry["id"]].endswith(f" - not available: {reasons}"), entry["id"]


def test_reasons_are_stable_across_runs(tmp_path, blocker):
    env = _all_hidden_env(tmp_path, blocker)
    for argv in (("build", "list", "--json"), ("build", "list"), ("build", "list", "--all")):
        a, b = _ok(_mace(tmp_path, env, *argv)), _ok(_mace(tmp_path, env, *argv))
        assert a.stdout == b.stdout, argv


# --- 4. a broken package refuses the run with the manifest's reason (BK82) -------------------------------------

def test_every_python_component_with_a_kind_has_a_run_row():
    declared = {c for k in builder.kinds() for c in k.components if deps.COMPONENTS[c].kind == "python"}
    rows = {p.values[0].component for p in RUNS}
    assert not declared - rows, f"no RUNS row for {sorted(declared - rows)}"


def _row_kind(row):
    """The row's kind, after a skip with the reason of any other component it needs that is missing here: the
    row's ``needs`` and every other component the kind declares (a grayed kind refuses before the import)."""
    kind = builder.get(row.kind)
    assert row.component in kind.components, (row.kind, kind.components)
    for name in dict.fromkeys((*row.needs, *kind.components)):
        if name == row.component:
            continue
        ok, reason = deps.status(name)
        if not ok:
            pytest.skip(reason.replace("{kind}", kind.title))
    return kind


@pytest.mark.parametrize("row", RUNS)
def test_a_broken_package_refuses_the_run_with_the_manifests_reason(tmp_path, blocker, row):
    kind = _row_kind(row)
    probe = deps.COMPONENTS[row.component]
    want = _package_reason(probe, row.subject or kind.title)
    r = _mace(tmp_path, _env(tmp_path, blocker, broken=(probe.target,)), "build", "run", row.kind, *row.argv,
              "--no-input")
    assert "Traceback" not in r.stderr, r.stderr[-3000:]
    assert r.returncode == 2, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    lines = [line for line in r.stderr.splitlines() if line.startswith("mace build run: ")]
    assert lines == [f"mace build run: {want}"], r.stderr[-2000:]
    assert "broken wheel" not in lines[0]                       # the import error goes to the log, not the reason


@pytest.mark.parametrize("row", HIDDEN)
def test_a_missing_package_refuses_the_run_with_the_manifests_reason(tmp_path, blocker, row):
    """The same run with the package not installed: exit 2 and the one reason ``build list`` gives (the reader's
    own subject where the file is read first, as for a broken package), no traceback, nothing written."""
    kind = _row_kind(row)
    probe = deps.COMPONENTS[row.component]
    want = _package_reason(probe, row.subject or kind.title)
    r = _mace(tmp_path, _env(tmp_path, blocker, hide=(probe.target,)), "build", "run", row.kind, *row.argv,
              "--no-input")
    assert "Traceback" not in r.stderr, r.stderr[-3000:]
    assert r.returncode == 2, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    lines = [line for line in r.stderr.splitlines() if line.startswith("mace build run: ")]
    assert lines == [f"mace build run: {want}"], r.stderr[-2000:]
    out = row.argv[row.argv.index("--out") + 1]
    assert not (tmp_path / out).exists(), out


# --- 5. build list loads nothing heavy (BUILDER_SCHEDULE.md rule 6) ----------------------------------------------

@pytest.fixture(scope="module")
def manifest_imports(tmp_path_factory):
    """The modules a fresh interpreter loads to build the manifest the way ``build list`` does."""
    tmp = tmp_path_factory.mktemp("bld_manifest_imports")
    env = _harness.make_env(tmp, pythonpath=REPO_ROOT)
    env.update(MACE_CONFIG_DIR=str(tmp / "cfg"), XDG_DATA_HOME=str(tmp / "xdgd"), XDG_CONFIG_HOME=str(tmp / "xdgc"))
    proc = subprocess.run([sys.executable, "-X", "importtime", "-c",
                           "import mace.builder.cli as c; c.registry().manifest()"],
                          cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=_harness.TIMEOUT)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return {n for n, _ in _harness.parse_importtime(proc.stderr)}


@pytest.mark.parametrize("argv", [("build", "list"), ("build", "list", "--all"), ("build", "list", "--json")],
                         ids=["list", "list-all", "list-json"])
def test_build_list_imports_nothing_on_the_deny_list(tmp_path, manifest_imports, argv):
    env = _harness.make_env(tmp_path)
    env.update(MACE_CONFIG_DIR=str(tmp_path / "cfg"), XDG_DATA_HOME=str(tmp_path / "xdgd"),
               XDG_CONFIG_HOME=str(tmp_path / "xdgc"))
    proc, entries, _ = _harness.run_importtime([MACE_CLI, "--no-banner", *argv], tmp_path / "cwd", env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert _harness.deny_hits(entries) == []
    names = {n for n, _ in entries}
    assert not [n for n in names if n.split(".")[:2] in (["mace", "gui"], ["mace", "database"])]
    first = {n for n in names if _harness.classify(n) == "first"}
    # the subcommand parses its arguments with the Builder's parser, whose help formatter is imported when the
    # parser is built (mace.utils.helpfmt: the standard library only)
    allowed = set(_harness.load_baseline()["help"]["first_party"]) | manifest_imports | {"mace.utils.helpfmt"}
    assert not first - allowed, sorted(first - allowed)


# --- 6. the blocker itself ---------------------------------------------------------------------------------------

_SEAM = r'''
import importlib.util, json, sys
out = {}
for name in sys.argv[1:]:
    try:
        found = importlib.util.find_spec(name) is not None
    except ImportError as e:
        found = type(e).__name__
    try:
        __import__(name)
        imported = "ok"
    except ImportError as e:
        imported = "%s: %s" % (type(e).__name__, e)
    out[name] = [found, imported]
print(json.dumps(out))
'''


def test_the_blocker_hides_and_breaks(tmp_path, blocker):
    env = _env(tmp_path, blocker, hide=("colorsys", "xml"), broken=("wave", "bldopt_not_installed_zz"))
    names = ("colorsys", "xml.dom", "wave", "bldopt_not_installed_zz", "fractions")
    r = subprocess.run([sys.executable, "-c", _SEAM, *names], cwd=str(tmp_path), env=env, text=True,
                       capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout)
    assert got["colorsys"] == ["ModuleNotFoundError", "ModuleNotFoundError: No module named 'colorsys'"]
    assert got["xml.dom"][1].startswith("ModuleNotFoundError")       # a hidden package's submodules are hidden too
    assert got["wave"] == [True, "ImportError: broken wheel"]
    assert got["bldopt_not_installed_zz"] == [True, "ImportError: broken wheel"]
    assert got["fractions"] == [True, "ok"]                           # a name not listed imports
    clean = subprocess.run([sys.executable, "-c", _SEAM, "colorsys", "wave"], cwd=str(tmp_path),
                           env=_env(tmp_path, blocker), text=True, capture_output=True, timeout=120)
    assert json.loads(clean.stdout) == {"colorsys": [True, "ok"], "wave": [True, "ok"]}
