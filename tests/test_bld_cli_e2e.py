"""``mace build`` end to end through the real ``mace_cli`` (BUILDER §13.1, BK1, BK7-BK8, BK35-BK38, BK47-BK49,
BK53, BK65, BK91, BK93-BK96; PB-A6 §2 (A)).

Every case runs ``mace_cli`` as a child with ``cwd`` in ``tmp_path``, no ``PYTHONPATH`` (the fake-kind cases put
only ``tests/gui`` on it), an isolated site file and the config and data folders in ``tmp_path``. Expected texts and
numbers come from the code they are about, read in this process, never typed: the refusal texts (``store``,
``classes``, ``record``, ``mace.gui.builder_routes``), the exit codes (``record._EXIT``, BK8/BK38), the rows
(``record.display_rows``), the deny list (``tests/data/startup_imports.json``, item 14's set) and the static help
(``COMMAND_HELP['build']`` itself). The nanotube's 24 atoms: an (n, n) armchair tube has 4n atoms per unit cell
(N = 4(n² + nm + m²)/d_R with d_R = 3n for m = n, so 12n²/3n; PB-A5a's chirality formula, ``briefs/W20/PB-A5b.md``
:44), 24 for n = 6.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, MACE_CLI, mace_env

GUI_TESTS = REPO_ROOT / "tests" / "gui"
MGO = REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
FAKES = {"MACE_BUILDER_TEST_HOOKS": "1", "MACE_BUILDER_TEST_KINDS": "bld_fake_kinds"}
M2 = "2 0 0 0 2 0 0 0 2"

_spec = importlib.util.spec_from_file_location("_bld_cli_startup_harness", REPO_ROOT / "tests" / "test_startup_imports.py")
_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_harness)


def _env(tmp_path, **extra):
    return mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                    XDG_CONFIG_HOME=str(tmp_path / "xdgc"), XDG_DATA_HOME=str(tmp_path / "xdgd"), **extra)


def mace(tmp_path, *args, cwd=None, stdin=None, fakes=False, env=None):
    e = dict(env) if env is not None else _env(tmp_path)
    if fakes:
        e.update(FAKES, PYTHONPATH=str(GUI_TESTS))
    cmd = [sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]]
    return subprocess.run(cmd, cwd=str(cwd or tmp_path), env=e, text=True, capture_output=True, timeout=600,
                          stdin=subprocess.DEVNULL if stdin is None else None, input=stdin)


def ok(r):
    assert r.returncode == 0, (r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    return r


def refused(r, text):
    assert r.returncode == 2, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    assert text in r.stderr, (text, r.stderr)
    return r


def _command_help(name):
    """``COMMAND_HELP[name]`` of mace_cli, read in a child (mace_cli is a script)."""
    code = ("import importlib.machinery, importlib.util, json\n"
            f"loader = importlib.machinery.SourceFileLoader('mace_cli_mod', {str(MACE_CLI)!r})\n"
            "spec = importlib.util.spec_from_loader('mace_cli_mod', loader)\n"
            "m = importlib.util.module_from_spec(spec)\n"
            "loader.exec_module(m)\n"
            f"print(json.dumps(m.COMMAND_HELP[{name!r}]))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True,
                       timeout=120, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def _sidecar(path):
    from mace.builder import record
    return record.read_sidecar(Path(path))


def _rows(path):
    from mace.builder import record
    return [[k, v] for k, v in record.display_rows(_sidecar(path))]


@pytest.fixture
def mgo(tmp_path):
    p = tmp_path / "MgO.cif"
    p.write_bytes(MGO.read_bytes())
    return p


# --- 1. list, run, refusals -------------------------------------------------------------------------------------

def test_list_json_is_the_manifest_and_hides_hidden_kinds(tmp_path):
    got = json.loads(ok(mace(tmp_path, "build", "list", "--json")).stdout)
    # the registry's manifest less the academic-only choices (BK70: the one listing filter, cli.listed_manifest)
    code = ("import json, mace.builder as B; from mace.builder.cli import listed_manifest as L; "
            "print(json.dumps(L(B.manifest())))")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=_env(tmp_path, PYTHONPATH=str(REPO_ROOT)),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert got == json.loads(r.stdout.strip().splitlines()[-1])
    ids = [k["id"] for k in got["kinds"]]
    assert "test.identity" not in ids and ids
    text = ok(mace(tmp_path, "build", "list")).stdout
    every = ok(mace(tmp_path, "build", "list", "--all")).stdout
    for k in got["kinds"]:
        assert ("  " + k["id"] + " " in every), k["id"]
        assert ("  " + k["id"] + " " in text) == k["available"], k["id"]
    n = sum(not k["available"] for k in got["kinds"])
    if n:                                    # CODES M2 / BUILDER §13.1's collapsed line
        assert f"{n} kind{'s are' if n != 1 else ' is'} not available here (use --all): " in text


FAKE_GRAYED = '''
from mace.builder.base import BuilderKind, Placement
KINDS = (BuilderKind(id="test.cligrayed", title="Fake grayed build", group="molecule", fn="bld_fake_kinds:molecule",
                     produces=(0,), components=("enumlib",), pool=True, placement=Placement("Build", order=999)),)
'''


def test_list_collapses_a_grayed_kind_into_one_line(tmp_path):
    (tmp_path / "bldcli_grayed.py").write_text(FAKE_GRAYED)
    env = _env(tmp_path, MACE_BUILDER_TEST_HOOKS="1", MACE_BUILDER_TEST_KINDS="bldcli_grayed",
               PATH="/nonexistent", PYTHONPATH=os.pathsep.join([str(tmp_path), str(GUI_TESTS)]))
    man = json.loads(ok(mace(tmp_path, "build", "list", "--json", env=env)).stdout)
    entry = next(k for k in man["kinds"] if k["id"] == "test.cligrayed")
    assert entry["available"] is False                # enum.x is not on PATH (deps.COMPONENTS["enumlib"])
    n = sum(not k["available"] for k in man["kinds"])
    text = ok(mace(tmp_path, "build", "list", env=env)).stdout
    assert "test.cligrayed" not in text
    assert f"{n} kind{'s are' if n != 1 else ' is'} not available here (use --all): " in text
    every = ok(mace(tmp_path, "build", "list", "--all", env=env)).stdout
    assert f"test.cligrayed" in every and entry["refusals"][0]["reason"] in every


def test_run_nano_tube_with_flags_writes_the_file_and_its_sidecar(tmp_path):
    pytest.importorskip("ase")
    r = ok(mace(tmp_path, "build", "run", "nano.tube", "--tube-n", "6", "--tube-kind", "armchair", "--no-input"))
    # the GUI's name prefill (BUILDER_UX_AUDIT B11, builder_preview.js nameOf's example C24_tube_6-6)
    out, side = tmp_path / "C24_tube_6-6.extxyz", tmp_path / "C24_tube_6-6.build.json"
    assert out.is_file() and side.is_file()
    from mace.gui.structures import read_structure
    assert len(read_structure(out)["numbers"]) == 24        # 4n for the armchair (6, 6) tube (docstring)
    rec = _sidecar(side)
    assert rec.recipe_dict()["kind"] == "nano.tube"
    assert "  n: 6 (yours)" in r.stdout and "  Element: C (default)" in r.stdout      # decision 58: each origin
    assert "  Bond length (Å): 1.42 (default)" in r.stdout
    again = mace(tmp_path, "build", "run", "nano.tube", "--no-input")
    from mace.builder import cli
    refused(again, cli.EXISTS.format(path="C24_tube_6-6.extxyz"))


def test_no_input_refuses_a_missing_required_value_with_validates_text(tmp_path):
    from mace.builder import default_registry
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    reg = default_registry()
    kind = reg.get("nano.cluster")
    _, refs = schema.validate_with_origins(reg.specs(kind), {}, PartialSelection(extra={"kind": kind.id}))
    assert refs
    refused(mace(tmp_path, "build", "run", "nano.cluster", "--no-input"), refs[0].reason)


def test_unknown_and_hidden_kinds_are_refused_with_unknown_kinds_text(tmp_path):
    from mace.builder import Registry, default_registry
    from mace.builder.base import UnknownKind
    reg = default_registry()
    for name in ("nosuch", "identity", "test.identity"):
        with pytest.raises(UnknownKind) as exc:
            Registry(reg.kinds()).get(name)
        refused(mace(tmp_path, "build", "run", name, "--no-input"), str(exc.value))


# --- 2. one build per periodicity, show = display_rows ----------------------------------------------------------

FOUR = [("cell.supercell", ["--input", "MgO.cif", "--supercell-matrix", M2], "supercell.cif", 3),
        ("cell.slab", ["--input", "MgO.cif", "--slab-hkl", "1", "0", "0", "--slab-layers", "2"], "slab.extxyz", 2),
        ("nano.tube", [], "tube_6-6.extxyz", 1),
        ("nano.cluster", ["--cluster-element", "Cu", "--cluster-shells", "2"], "icosahedron.extxyz", 0)]


def hill(numbers):
    """The Hill formula (C, then H, then the other elements alphabetically; without C every element
    alphabetically), counts of 1 left out: the GUI's readout formula, which its name prefill starts with."""
    from ase.data import chemical_symbols
    n = {}
    for z in numbers:
        n[chemical_symbols[int(z)]] = n.get(chemical_symbols[int(z)], 0) + 1
    order = (["C", "H"] if "C" in n else []) + sorted(e for e in n if "C" not in n or e not in ("C", "H"))
    return "".join(e + (str(n[e]) if n[e] > 1 else "") for e in order if e in n)


@pytest.mark.parametrize("kind, flags, name, dim", FOUR, ids=[f[0] for f in FOUR])
def test_one_build_per_periodicity_and_show_is_the_build_tabs_rows(tmp_path, mgo, kind, flags, name, dim):
    pytest.importorskip("ase")
    ok(mace(tmp_path, "build", "run", kind, *flags, "--no-input"))
    (out,) = [p for p in tmp_path.iterdir() if p.suffix in (".cif", ".extxyz") and p.name != "MgO.cif"]
    assert (tmp_path / (out.stem + ".build.json")).is_file()
    from mace.gui.structures import read_structure
    assert sum(bool(x) for x in read_structure(out)["pbc"]) == dim
    # the default name is the GUI's: <formula>_<kind suffix> (B11), the formula the file's own
    assert out.name == f"{hill(read_structure(out)['numbers'])}_{name}", out.name
    name = out.name
    shown = json.loads(ok(mace(tmp_path, "build", "show", name, "--json")).stdout)
    assert shown == _rows(out.with_name(out.stem + ".build.json"))
    text = ok(mace(tmp_path, "build", "show", name)).stdout
    for label, value in shown:
        assert any(line.startswith(label) and line.rstrip().endswith(value) for line in text.splitlines()), label


# --- 3. save ------------------------------------------------------------------------------------------------------

def test_save_into_a_materials_db(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import store
    from mace.builder.store import _ReadOnlyDb
    from mace.core.identity import structure_fingerprint
    from mace.database.materials import MaterialDatabase
    from mace.gui import builder_routes as BR
    ok(mace(tmp_path, "build", "run", "nano.tube", "--no-input", "--out", "nano_tube.extxyz"))
    rec = _sidecar(tmp_path / "nano_tube.build.json")
    from mace.builder import cli
    s = cli.read_structure(tmp_path / "nano_tube.extxyz")
    # the 1D file is boxed (BK36), so it fails (i) and saves through (ii), the rebuild compare (§1.4)
    assert structure_fingerprint(s) != dict(rec.provenance)["fingerprint"]
    db = tmp_path / "materials.db"
    r = ok(mace(tmp_path, "build", "save", "nano_tube.extxyz", "--db", db))
    mid = store.default_id(rec)
    assert mid in r.stdout
    assert MaterialDatabase(str(db)).get_build_record(mid).to_dict() == rec.to_dict()
    assert _ReadOnlyDb(db).get_build_record(mid).to_dict() == rec.to_dict()
    assert (tmp_path / f"{mid}.extxyz").is_file() and (tmp_path / f"{mid}.build.json").is_file()
    refused(mace(tmp_path, "build", "save", "nano_tube.extxyz", "--db", db), store.TAKEN_ID.format(token=mid, e=mid))
    shown = json.loads(ok(mace(tmp_path, "build", "show", mid, "--db", db, "--json")).stdout)
    assert shown == _rows(tmp_path / "nano_tube.build.json")
    # an edited file: one coordinate changed
    lines = (tmp_path / "nano_tube.extxyz").read_text().splitlines()
    parts = lines[2].split()
    parts[1] = f"{float(parts[1]) + 0.25:.8f}"
    lines[2] = " ".join(parts)
    (tmp_path / "edited.extxyz").write_text("\n".join(lines) + "\n")
    (tmp_path / "edited.build.json").write_bytes((tmp_path / "nano_tube.build.json").read_bytes())
    r = refused(mace(tmp_path, "build", "save", "edited.extxyz", "--db", db, "--name", "edited"),
                BR.EDITED.split(", or save the edited structure")[0])
    assert cli.EDITED in r.stderr
    refused(mace(tmp_path, "build", "save", "nano_tube.extxyz", "--db", db, "--name", "other", "--folder", "nothere"),
            store.NO_FOLDER.format(folder="nothere"))
    # a file with no sidecar
    (tmp_path / "plain.extxyz").write_bytes((tmp_path / "nano_tube.extxyz").read_bytes())
    refused(mace(tmp_path, "build", "save", "plain.extxyz", "--db", db), BR.NO_RECORD)
    assert cli.NO_RECORD == BR.NO_RECORD and cli.NO_MATERIAL_RECORD == BR.NO_MATERIAL_RECORD


def test_run_save_stores_the_build_itself(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import store
    from mace.database.materials import MaterialDatabase
    db = tmp_path / "materials.db"
    ok(mace(tmp_path, "build", "run", "nano.cluster", "--cluster-element", "Cu", "--save", "--db", db, "--no-input"))
    ids = [m["material_id"] for m in MaterialDatabase(str(db)).get_all_materials()]
    assert len(ids) == 1
    rec = MaterialDatabase(str(db)).get_build_record(ids[0])
    assert ids[0] == store.default_id(rec) and (tmp_path / f"{ids[0]}.extxyz").is_file()


# --- 4. rebuild ---------------------------------------------------------------------------------------------------

def test_rebuild_verdicts_and_exit_codes(tmp_path, mgo):
    pytest.importorskip("ase")
    from mace.builder import record
    ok(mace(tmp_path, "build", "run", "nano.tube", "--no-input", "--out", "nano_tube.extxyz"))
    r = mace(tmp_path, "build", "rebuild", "nano_tube.build.json")
    assert r.returncode == record._EXIT["same"] and r.stdout.startswith("Rebuild: same")
    r = mace(tmp_path, "build", "rebuild", "nano_tube.build.json", "--compare", "nano_tube.extxyz")
    assert r.returncode == record._EXIT["same"] and r.stdout.startswith("Rebuild: same"), r.stdout
    db = tmp_path / "materials.db"
    ok(mace(tmp_path, "build", "save", "nano_tube.extxyz", "--db", db))
    mid = record.read_sidecar(tmp_path / "nano_tube.build.json")
    from mace.builder import store
    r = mace(tmp_path, "build", "rebuild", store.default_id(mid), "--db", db)
    assert r.returncode == record._EXIT["same"] and r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)
    # a build from a file whose input then changes: BK37's refusal
    ok(mace(tmp_path, "build", "run", "supercell", "--input", "MgO.cif", "--supercell-matrix", M2, "--no-input",
            "--out", "MgO_supercell.cif"))
    r = mace(tmp_path, "build", "rebuild", "MgO_supercell.build.json")
    assert r.returncode == 0, r.stderr
    mgo.write_text(mgo.read_text() + "\n# changed\n")
    r = mace(tmp_path, "build", "rebuild", "MgO_supercell.build.json")
    assert r.returncode == record._EXIT["refused"] and r.stdout.startswith("Rebuild: refused")
    assert "the input MgO.cif changed since the build" in r.stderr


def test_rebuild_resolves_relative_inputs_against_root(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import record
    served = tmp_path / "served"
    (served / "structures").mkdir(parents=True)
    (served / "structures" / "MgO.cif").write_bytes(MGO.read_bytes())
    (served / "out").mkdir()
    # a record as the GUI writes it: its input path relative to the served folder
    ok(mace(tmp_path, "build", "run", "supercell", "--input", "structures/MgO.cif", "--supercell-matrix", M2,
            "--out", "out/sc.cif", "--no-input", cwd=served))
    assert record.read_sidecar(served / "out" / "sc.build.json").recipe_dict()["inputs"][0]["path"] == "structures/MgO.cif"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    r = mace(tmp_path, "build", "rebuild", served / "out" / "sc.build.json", "--root", served, cwd=elsewhere)
    assert r.returncode == record._EXIT["same"] and r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)
    r = mace(tmp_path, "build", "rebuild", served / "out" / "sc.build.json", cwd=elsewhere)
    assert r.returncode == record._EXIT["refused"]
    assert "the input structures/MgO.cif changed since the build" in r.stderr


# --- 5. classes ----------------------------------------------------------------------------------------------------

def test_class_save_list_show_and_the_jobs_refusals(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import classes
    ok(mace(tmp_path, "build", "run", "nano.tube", "--no-input", "--out", "nano_tube.extxyz"))
    ok(mace(tmp_path, "build", "class", "save", "nano_tube.extxyz", "--name", "tube", "--notes", "one"))
    lib = tmp_path / ".mace" / "builder" / "classes"
    path = lib / "tube@1.json"
    before = path.read_bytes()
    ok(mace(tmp_path, "build", "class", "save", "nano_tube.extxyz", "--name", "tube", "--version", "1", "--notes", "one"))
    assert path.read_bytes() == before                         # the same class again: a no-op (BK53)
    refused(mace(tmp_path, "build", "class", "save", "nano_tube.extxyz", "--name", "tube", "--version", "1",
                 "--notes", "two"), classes.CONFLICT.format(name="tube", version=1))
    listed = ok(mace(tmp_path, "build", "class", "list")).stdout
    assert "tube@1" in listed and "project" in listed
    shown = json.loads(ok(mace(tmp_path, "build", "class", "show", "tube@1")).stdout)
    assert shown == classes.load_class(path).to_dict()
    # the user library: MACE_CONFIG_DIR first, else $XDG_CONFIG_HOME/mace (license_ack.config_dir)
    ok(mace(tmp_path, "build", "class", "save", "nano_tube.extxyz", "--name", "mine", "--library", "user"))
    assert (tmp_path / "cfg" / "builder" / "classes" / "mine@1.json").is_file()
    env = _env(tmp_path)
    del env["MACE_CONFIG_DIR"]
    ok(mace(tmp_path, "build", "class", "save", "nano_tube.extxyz", "--name", "xdg", "--library", "user", env=env))
    assert (tmp_path / "xdgc" / "mace" / "builder" / "classes" / "xdg@1.json").is_file()
    # the enumeration jobs (BK54, BK61, BK64) with the seam's enumerating fakes (tests/bld_jobs_kinds.py): a class
    # without an enumerate block is refused; one with it applies into a job folder that mace build jobs lists; a
    # canceled job resumes to the uninterrupted index; a large run starts with --yes
    import bld_jobs_kinds
    from mace.builder import Registry, jobs
    refused(mace(tmp_path, "build", "class", "apply", "tube@1", "--out", "job"),
            classes.NO_ENUMERATE.format(tag="tube@1"))
    jenv = {**_env(tmp_path), "MACE_BUILDER_TEST_HOOKS": "1", "MACE_BUILDER_TEST_KINDS": "bld_jobs_kinds",
            "PYTHONPATH": str(REPO_ROOT / "tests")}
    enum = json.dumps({"kind": "fakejob.shift", "params": {"shift.count": 3}})
    ok(mace(tmp_path, "build", "class", "save", "nano_tube.extxyz", "--name", "tubes", "--enumerate", enum, env=jenv))
    ok(mace(tmp_path, "build", "class", "apply", "tubes@1", "--out", "job", env=jenv))
    listed = json.loads(ok(mace(tmp_path, "build", "jobs", "job")).stdout)
    assert listed["total"] == 3 and listed["job"]["record"]["material_class"] == "tubes@1"
    reg = Registry(bld_jobs_kinds.KINDS)
    jobs.run(reg.get("fakejob.chain0d"), out=tmp_path / "ref", values={"chain.count": 6}, registry=reg)

    class Cancel:                                  # canceled at its fourth check: three candidates written
        canceled, checks = False, 0

        def progress(self, fraction, message="", force=False):
            pass

        def check(self):
            self.checks += 1
            if self.checks == 4:
                self.canceled = True
                raise RuntimeError("canceled")
    with pytest.raises(RuntimeError):
        jobs.run(reg.get("fakejob.chain0d"), out=tmp_path / "res", values={"chain.count": 6}, registry=reg,
                 ctx=Cancel())
    assert len(jobs.listing(tmp_path / "res")["lines"]) == 3
    assert json.loads(ok(mace(tmp_path, "build", "run", "--resume", "res", env=jenv)).stdout)["count"] == 6
    assert (tmp_path / "res" / "index.jsonl").read_bytes() == (tmp_path / "ref" / "index.jsonl").read_bytes()
    big = json.loads(ok(mace(tmp_path, "build", "run", "fakejob.large", "--out", "big", "--yes", env=jenv)).stdout)
    assert big["count"] == 5 and big["status"] == "done"


def test_a_large_run_without_yes_is_refused_off_a_terminal(tmp_path):
    from mace.builder import cli, jobs
    jenv = {**_env(tmp_path), "MACE_BUILDER_TEST_HOOKS": "1", "MACE_BUILDER_TEST_KINDS": "bld_jobs_kinds",
            "PYTHONPATH": str(REPO_ROOT / "tests")}
    import bld_jobs_kinds
    from mace.builder import Registry
    reg = Registry(bld_jobs_kinds.KINDS)
    text = jobs.LARGE_RUN.format(estimate=jobs.describe(jobs.estimate(reg.get("fakejob.large"), registry=reg)))
    r = refused(mace(tmp_path, "build", "run", "fakejob.large", "--out", "big", env=jenv), f"{cli.PROG} run: {text}")
    assert not (tmp_path / "big").exists() and r.stdout == ""


# --- 6. fake kinds through the seam ------------------------------------------------------------------------------

def test_fake_kinds_need_the_seam(tmp_path):
    from mace.builder import Registry, default_registry
    from mace.builder.base import UnknownKind
    with pytest.raises(UnknownKind) as exc:
        Registry(default_registry().kinds()).get("test.fakeseed")
    refused(mace(tmp_path, "build", "run", "test.fakeseed", "--no-input"), str(exc.value))
    env = _env(tmp_path, MACE_BUILDER_TEST_KINDS="bld_fake_kinds", PYTHONPATH=str(GUI_TESTS))   # one variable alone
    refused(mace(tmp_path, "build", "run", "test.fakeseed", "--no-input", env=env), str(exc.value))


def test_a_seeded_fake_kind_replays_its_recorded_seed(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import record
    ok(mace(tmp_path, "build", "run", "test.fakeseed", "--no-input", "--out", "a.extxyz", fakes=True))
    seed = record.read_sidecar(tmp_path / "a.build.json").recipe_dict()["seed"]
    assert isinstance(seed, int)                                # drawn and recorded (§2.3)
    ok(mace(tmp_path, "build", "run", "test.fakeseed", "--seed", seed, "--no-input", "--out", "b.extxyz", fakes=True))
    assert (tmp_path / "a.extxyz").read_bytes() == (tmp_path / "b.extxyz").read_bytes()
    r = mace(tmp_path, "build", "rebuild", "a.build.json", fakes=True)
    # the fake declares replay="stored" (tests/gui/bld_fake_kinds.py): its verdict is stored, exit 0 (BK38)
    assert r.returncode == record._EXIT["stored"] and r.stdout.startswith("Rebuild: stored"), (r.stdout, r.stderr)


def test_setup_hooks_through_the_seam(tmp_path):
    r = ok(mace(tmp_path, "build", "setup", "ketcher", fakes=True))
    assert "fake setup: nothing to fetch" in r.stdout
    r = mace(tmp_path, "build", "setup", "epinet", fakes=True)
    assert r.returncode == 2
    assert not (tmp_path / "cfg" / "licenses").exists()        # nothing recorded without the license flag
    from mace.builder import cli
    refused(mace(tmp_path, "build", "setup", "nothere"), cli.NO_SETUP.format(tool="nothere"))


def test_jobs_lists_a_job_folder_as_listing_does(tmp_path):
    from mace.builder import jobs
    out = tmp_path / "job"
    out.mkdir()
    (out / jobs.JOB_FILE).write_text(json.dumps({"kind": "test.fakeenum", "count": 3}))
    lines = [json.dumps({"index": i, "token": f"c{i}"}) for i in range(3)]
    (out / jobs.INDEX_FILE).write_text("\n".join(lines) + "\n" + '{"index": 3')      # a partial last line (BK61)
    got = json.loads(ok(mace(tmp_path, "build", "jobs", "job", "--offset", "1", "--limit", "5", fakes=True)).stdout)
    assert got == jobs.listing(out, offset=1, limit=5)
    from mace.builder import cli
    refused(mace(tmp_path, "build", "jobs", "nothere"), cli.NO_JOB.format(out="nothere"))


# --- 7. the TUI ----------------------------------------------------------------------------------------------------

def test_interactive_run_through_answer_driver_builds_what_the_flags_build(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import default_registry
    from mace.codes import schema
    reg = default_registry()
    specs = reg.specs(reg.get("nano.tube"))
    values = {"tube.kind": "zigzag", "tube.n": 8, "tube.bond": 1.40}
    spec = {"rules": schema.tui_answer_rules(specs, values, label="Builder"),
            "known": schema.tui_known_questions(specs, label="Builder")}
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps(spec))
    transcript = tmp_path / "transcript.json"
    cmd = [sys.executable, str(DRIVER), str(rules), str(transcript), str(MACE_CLI), "--no-banner", "build", "run",
           "nano.tube", "--interactive", "--out", "tui.extxyz"]
    r = subprocess.run(cmd, cwd=str(tmp_path), env=_env(tmp_path), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:], transcript.read_text() if transcript.exists() else "")
    ok(mace(tmp_path, "build", "run", "nano.tube", "--tube-kind", "zigzag", "--tube-n", "8", "--tube-bond", "1.40",
            "--out", "flags.extxyz", "--no-input"))
    assert (tmp_path / "tui.extxyz").read_bytes() == (tmp_path / "flags.extxyz").read_bytes()
    assert _sidecar(tmp_path / "tui.build.json") == _sidecar(tmp_path / "flags.build.json")


# --- 8. startup, help, the static texts ----------------------------------------------------------------------------

@pytest.mark.parametrize("argv", [("--help",), ("build", "--help"), ("help", "build")], ids=["help", "build-help",
                                                                                          "help-build"])
def test_help_imports_only_item_14s_set(tmp_path, argv):
    proc, entries, _ = _harness.run_importtime([MACE_CLI, *argv], tmp_path / "cwd", _harness.make_env(tmp_path))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert _harness.deny_hits(entries) == []
    summary = _harness.summarize(entries, _harness.bare_names())
    base = _harness.load_baseline()["help"]
    assert not set(summary["first_party"]) - set(base["first_party"])
    assert not set(summary["third_party_direct"]) - set(base["third_party_direct"])
    assert not [n for n, _ in entries if n.startswith("mace.builder")]


def test_static_help_subcommand_help_and_bare_build(tmp_path):
    static = _command_help("build")
    a, b = ok(mace(tmp_path, "help", "build")), ok(mace(tmp_path, "build", "--help"))
    assert a.stdout == b.stdout and a.stdout.strip() == static.strip()
    sub = ok(mace(tmp_path, "build", "list", "--help")).stdout
    assert sub != b.stdout and "Usage: mace build list" in sub
    assert "--tube-n" in ok(mace(tmp_path, "build", "run", "nano.tube", "--help")).stdout     # the early hand-off
    bare = mace(tmp_path, "build")
    assert bare.returncode == 2 and static.strip() in bare.stdout


def test_plotting_help_carries_pl_is_thermo_lines(tmp_path):
    # the text PL-I's brief §1.6 fixes (briefs/W21/PL-I.md:35), written here because mace plotting --help is static
    text = ok(mace(tmp_path, "plotting", "--help")).stdout
    for line in ("  --thermo              LAMMPS MD thermo view: T, energies, 3D pressure vs time",
                 "                        read from materials.db (--db PATH, --format json)",
                 # the --db line as the database CLI work wrote it (it also names the plots drawn from stored arrays)
                 "  --db PATH             The materials.db for the captions, for --thermo, and to",
                 "                        draw a band, DOS, phonon, spectrum, COOP/COHP, 2D map",
                 "                        or cube plot whose files are not here (the arrays its",
                 "                        extraction stored; default: the one beside or above the",
                 "                        files; none: no database)",
                 "Plot CRYSTAL23 calculation outputs (band structures, DOS, structures,",
                 "cube volumetrics, orbitals, FREQ vibrational modes) and the thermo series of",
                 "a LAMMPS MD run (--thermo). Quantum ESPRESSO outputs are not plotted here",
                 "yet; CIF structures (--structure) are, whichever code they are for."):
        assert line + "\n" in text, line
    assert "LAMMPS outputs are not plotted here yet" not in " ".join(text.split())


# --- 9. BK96: one supercell function ----------------------------------------------------------------------------

def test_supercell_kind_and_mace_supercell_are_one_function():
    import mace.builder as B
    import mace.gui.builders as GB
    assert B.resolve(B.get("cell.supercell").fn) is GB.supercell


SUPER = [("3D", "MgO.cif", None, ["2", "2", "2"], M2),
         ("2D", "MgO_slab.extxyz", ["cell.slab", "--input", "MgO.cif", "--slab-hkl", "1", "0", "0", "--slab-layers", "2",
                                    "--out", "MgO_slab.extxyz"], ["2", "2", "1"], "2 0 0 0 2 0 0 0 1"),
         ("1D", "nano_tube.extxyz", ["nano.tube", "--out", "nano_tube.extxyz"], ["2", "1", "1"], "2 0 0 0 1 0 0 0 1")]


@pytest.mark.parametrize("dim, src, make, n, matrix", SUPER, ids=[s[0] for s in SUPER])
def test_mace_supercell_and_build_run_supercell_write_equal_structures(tmp_path, mgo, dim, src, make, n, matrix):
    pytest.importorskip("ase")
    from mace.builder import cli
    if make:
        ok(mace(tmp_path, "build", "run", *make, "--no-input"))
    ok(mace(tmp_path, "supercell", src, *n, "--format", "extxyz", "-o", "old.extxyz"))
    ok(mace(tmp_path, "build", "run", "supercell", "--input", src, "--supercell-matrix", matrix, "--no-input",
            "--out", "new" + (".cif" if dim == "3D" else ".extxyz")))
    old = cli.read_structure(tmp_path / "old.extxyz")
    new = cli.read_structure(tmp_path / ("new" + (".cif" if dim == "3D" else ".extxyz")))
    periodic = [i for i in range(3) if new.pbc[i]]
    assert old.pbc == new.pbc and list(old.numbers) == list(new.numbers)
    flat = lambda rows: [x for r in rows for x in r]  # noqa: E731
    assert flat(old.lattice[i] for i in periodic) == pytest.approx(flat(new.lattice[i] for i in periodic), abs=1e-6)
    # the two writers' boxes may differ along non-periodic axes (a translation, undone by aligned); 1e-4 Å covers
    # the CIF's printed precision of the 3D case
    assert flat(cli.aligned(old, new).positions) == pytest.approx(flat(new.positions), abs=1e-4)


# --- 10. FIX-P1: save --root, refusals as text, checks before the build, report kinds, names ---------------------

def _slab_in_a(tmp_path):
    """A slab built in ``a/`` from ``a/MgO.cif`` (its record's input path relative to ``a/``), and an empty ``b/``."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "MgO.cif").write_bytes(MGO.read_bytes())
    ok(mace(tmp_path, "build", "run", "cell.slab", "--input", "MgO.cif", "--slab-hkl", "1", "0", "0", "--slab-layers", "2",
            "--no-input", "--out", "slab.extxyz", cwd=a))
    return a, b


def test_save_takes_root_and_an_unchecked_record_is_not_called_edited(tmp_path):
    """REVIEW-P1-A M3's probe: ``save ../a/slab.extxyz`` from ``b/`` cannot read the record's input ``MgO.cif``
    (relative to ``a/``), so the record cannot be checked: that is said in its own words (never EDITED, the file was
    not changed) with ``--root``'s hint; ``--root ../a`` (rebuild's flag) saves it."""
    pytest.importorskip("ase")
    from mace.builder import cli, store
    a, b = _slab_in_a(tmp_path)
    r = refused(mace(tmp_path, "build", "save", "../a/slab.extxyz", "--db", "materials.db", cwd=b),
                "this structure's build record could not be checked (rebuild: refused: ")
    assert cli.EDITED not in r.stderr and "give --root DIR (the folder the build ran in) or build it again" in r.stderr
    r = ok(mace(tmp_path, "build", "save", "../a/slab.extxyz", "--db", "materials.db", "--root", "../a", cwd=b))
    import re
    mid = re.search(r"^Saved (\S+) to ", r.stdout, re.M).group(1)
    assert store._ReadOnlyDb(b / "materials.db").get_material(mid) is not None
    help_text = ok(mace(tmp_path, "build", "save", "--help")).stdout
    assert "--root DIR" in help_text and "the folder the record's relative input paths are in" in help_text


FAKE_SETUP = '''
from mace.core.refusal import Refusal, RefusedError
KINDS = ()
SETUP = {"refusing": "bldcli_refusing:refuse"}


def refuse(*, yes, accept_academic, tty, ask, out):
    raise RefusedError([Refusal("the refusing tool is not available here", category="build")])
'''


def test_a_refused_error_ends_in_its_reason_and_exit_2_never_a_traceback(tmp_path):
    """REVIEW-P1-A finding 7: ``main`` catches ``RefusedError`` too (a setup hook, PB-A7's job runs): the reason on
    stderr after ``mace build <subcommand>:``, exit 2 (BK8)."""
    (tmp_path / "bldcli_refusing.py").write_text(FAKE_SETUP)
    env = _env(tmp_path, MACE_BUILDER_TEST_HOOKS="1", MACE_BUILDER_TEST_KINDS="bldcli_refusing",
               PYTHONPATH=str(tmp_path))
    r = refused(mace(tmp_path, "build", "setup", "refusing", env=env),
                "mace build setup: the refusing tool is not available here")
    assert "Traceback" not in r.stderr


def test_out_is_checked_before_the_build(tmp_path):
    """REVIEW-P1-A finding 8: a wrong suffix for the kind's result (a 0D cluster as .cif) and an existing --out
    without --yes are refused before anything is built: no summary is printed and nothing is written."""
    pytest.importorskip("ase")
    from mace.builder import cli
    r = refused(mace(tmp_path, "build", "run", "nano.cluster", "--cluster-element", "Cu", "--no-input", "--out", "x.cif"),
                cli.WRONG_SUFFIX.format(what="a 0D result", ext=".extxyz"))
    assert r.stdout == "" and not (tmp_path / "x.cif").exists()
    (tmp_path / "t.extxyz").write_text("kept\n")
    r = refused(mace(tmp_path, "build", "run", "nano.tube", "--no-input", "--out", "t.extxyz"),
                cli.EXISTS.format(path="t.extxyz"))
    assert r.stdout == "" and (tmp_path / "t.extxyz").read_text() == "kept\n"


def test_a_report_kind_prints_its_report_summary_and_record(tmp_path, mgo):
    """REVIEW-P1-A finding 9: a report kind prints MCP's object ``{report, summary, record}`` (``builder_<kind>``'s
    answer), and ``--out`` writes the report and its record, which ``rebuild --compare`` reads back (BK40)."""
    pytest.importorskip("ase")
    from mace.builder import record
    r = ok(mace(tmp_path, "build", "run", "test.fakereport", "--input", "MgO.cif", "--no-input", fakes=True))
    doc = json.loads(r.stdout[r.stdout.index("{"):])
    assert sorted(doc) == ["record", "report", "summary"]
    assert doc["report"]["n_atoms"] == 8 and doc["summary"] == "8 atoms"      # MgO.cif: 4 Mg + 4 O (its atom sites)
    ok(mace(tmp_path, "build", "run", "test.fakereport", "--input", "MgO.cif", "--no-input", "--out", "rep.json",
            fakes=True))
    assert json.loads((tmp_path / "rep.json").read_text()) == doc["report"]
    assert record.read_sidecar(tmp_path / "rep.build.json").recipe_dict()["kind"] == "test.fakereport"
    r = mace(tmp_path, "build", "rebuild", "rep.build.json", "--compare", "rep.json", fakes=True)
    assert r.returncode == 0 and r.stdout.startswith("Rebuild: same"), (r.stdout, r.stderr)


def test_refusals_name_the_flag_to_give(tmp_path, mgo):
    """REVIEW-P1-A finding 10 (BUILDER_UX_AUDIT B9): a kind that builds from a structure, run without one, asks for
    ``--input PATH or --material ID``; the rebuild of a build from a material without its database asks for
    ``--db PATH``; ``--frame`` without ``--input`` is refused, not ignored."""
    pytest.importorskip("ase")
    r = refused(mace(tmp_path, "build", "run", "supercell", "--supercell-matrix", M2, "--no-input"),
                "give --input PATH or --material ID")
    assert "needs an open structure" not in r.stderr
    ok(mace(tmp_path, "build", "run", "supercell", "--input", "MgO.cif", "--supercell-matrix", "1 0 0 0 1 0 0 0 1",
            "--no-input", "--save", "--db", "m.db", "--name", "mgo-one"))
    ok(mace(tmp_path, "build", "run", "supercell", "--material", "mgo-one", "--db", "m.db", "--supercell-matrix", M2,
            "--no-input", "--out", "big.cif"))
    r = mace(tmp_path, "build", "rebuild", "big.build.json", "--db", "none.db")
    assert r.returncode == 2 and "give --db PATH" in r.stderr and "needs an open structure" not in r.stderr, r.stderr
    refused(mace(tmp_path, "build", "run", "supercell", "--frame", "2", "--supercell-matrix", M2, "--no-input"),
            "--frame needs --input")


def test_options_before_the_kind_keep_their_values(tmp_path, mgo):
    """REVIEW-P1-A nit 28: the KIND after the options is found as the first word that is no option's value, so
    ``--name supercell --save supercell`` takes ``supercell`` as the name and the kind."""
    pytest.importorskip("ase")
    from mace.builder.store import _ReadOnlyDb
    ok(mace(tmp_path, "build", "run", "--name", "supercell", "--save", "--db", "m.db", "supercell", "--input",
            "MgO.cif", "--supercell-matrix", "1 0 0 0 1 0 0 0 1", "--no-input"))
    assert _ReadOnlyDb(tmp_path / "m.db").get_material("supercell") is not None


def _js_name_examples():
    """The name prefill examples builder_preview.js's nameOf documents (``§1.8: the name prefill, <formula>_<kind
    suffix> (C24_tube_6-6, Au85_wulff, C9H8O4)``) and the kinds its suffix table names."""
    import re
    js = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "builder_preview.js").read_text(encoding="utf-8")
    examples = re.search(r"<formula>_<kind suffix> \(([^)]*)\)", js).group(1).split(", ")
    body = js[js.index("export function nameOf"):]
    body = body[:body.index("\n}\n")]
    return examples, re.findall(r'"([a-z]+\.[a-z_]+)": \(\) =>', body)


def test_default_names_follow_the_guis_name_prefill():
    """REVIEW-P1-A finding 13 (decided: follow the GUI): ``mace build`` and MCP name a result as the GUI's name
    prefill does (BUILDER_UX_AUDIT B11), one rule in ``mace.builder.cli``: the JS table's documented examples and
    its kinds (``wire.direction``, the key nano.wire has)."""
    from mace.builder import cli
    examples, kinds = _js_name_examples()
    assert examples == ["C24_tube_6-6", "Au85_wulff", "C9H8O4"]
    assert cli.name_of("nano.tube", "C24", {"tube.kind": "armchair", "tube.n": 6}) == examples[0]
    assert cli.name_of("nano.wulff", "Au85", {}) == examples[1]
    assert cli.name_of("molecule.from_smiles", "C9H8O4", {"smiles.text": "CC(=O)Oc1ccccc1C(=O)O"}) == examples[2]
    assert sorted(kinds) == sorted(cli.NAME_SUFFIX)
    assert cli.name_of("nano.tube", "C28", {"tube.kind": "zigzag", "tube.n": 7}) == "C28_tube_7-0"
    assert cli.name_of("nano.tube", "C", {"tube.kind": "chiral", "tube.n": 7, "tube.m": 1}) == "C_tube_7-1"
    assert cli.name_of("nano.wire", "Au", {"wire.direction": [1, 1, 0]}) == "Au_wire_110"
    assert cli.name_of("cell.supercell", "Mg32O32", {}) == "Mg32O32_supercell"
    assert cli.name_of("nano.cluster", "Cu13", {}) == "Cu13_icosahedron"


def test_the_kind_help_reads_cleanly(tmp_path):
    """REVIEW-P1-A nit 28: one pair of parentheses around the kind id in a title that has its own; a count of unit
    cells reads ``CELLS`` (``labels.metavar``'s count-unit rule); ``mace mcp --list-tools`` sizes its name column
    from the longest name, so a Builder tool's description never runs into its name."""
    text = ok(mace(tmp_path, "build", "run", "nano.cluster", "--help")).stdout
    assert ") (nano.cluster)" not in " ".join(text.split()) and "nano.cluster" in text
    text = ok(mace(tmp_path, "build", "run", "nano.tube", "--help")).stdout
    assert "--tube-length CELLS" in text and "(unit cells) (unit cells)" not in text
    tools = ok(mace(tmp_path, "mcp", "--list-tools", "--root", tmp_path)).stdout
    rows = [ln for ln in tools.splitlines() if ln.startswith("  ") and not ln.startswith("   ")]
    starts = set()
    for ln in rows:
        name, _, rest = ln[2:].partition(" ")
        assert rest.startswith(" "), ln                      # two spaces at least between a name and its text
        starts.add(len(ln) - len(ln[2 + len(name):].lstrip()))
    assert len(starts) == 1, sorted(starts)
