"""The nine CRYSTAL readers, the CRYSTAL error table and the recovery detector moved into mace/codes/crystal/
(MACE 1.1.7): each old path is a shim that is the moved module itself, so names, patches, script runs and
by-path loads behave as before the move."""
import ast
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

TIMEOUT = 300
CRYSTAL = REPO_ROOT / "mace" / "codes" / "crystal"

# (old dotted, new dotted, old file, new file); the order of the moves (the nine readers, then the error
# table and the recovery detector)
MOVES = [
    ("mace.utils.fermi_level", "mace.codes.crystal.properties.fermi_level",
     "mace/utils/fermi_level.py", "mace/codes/crystal/properties/fermi_level.py"),
    ("mace.utils.transport_mesh", "mace.codes.crystal.properties.transport_mesh",
     "mace/utils/transport_mesh.py", "mace/codes/crystal/properties/transport_mesh.py"),
    ("mace.utils.dat_file_processor", "mace.codes.crystal.properties.dat_file_processor",
     "mace/utils/dat_file_processor.py", "mace/codes/crystal/properties/dat_file_processor.py"),
    ("mace.utils.calc_detection", "mace.codes.crystal.detect",
     "mace/utils/calc_detection.py", "mace/codes/crystal/detect.py"),
    ("mace.utils.formula_extractor", "mace.codes.crystal.formula_extractor",
     "mace/utils/formula_extractor.py", "mace/codes/crystal/formula_extractor.py"),
    ("mace.utils.settings_extractor", "mace.codes.crystal.settings_extractor",
     "mace/utils/settings_extractor.py", "mace/codes/crystal/settings_extractor.py"),
    ("mace.utils.out_convergence", "mace.codes.crystal.facts",
     "mace/utils/out_convergence.py", "mace/codes/crystal/facts.py"),
    ("mace.completion_checker", "mace.codes.crystal.classify",
     "mace/completion_checker.py", "mace/codes/crystal/classify.py"),
    ("mace.utils.property_extractor", "mace.codes.crystal.properties.extractor",
     "mace/utils/property_extractor.py", "mace/codes/crystal/properties/extractor.py"),
    ("mace.utils.crystal_errors", "mace.codes.crystal.recovery.crystal_errors",
     "mace/utils/crystal_errors.py", "mace/codes/crystal/recovery/crystal_errors.py"),
    ("mace.recovery.detector", "mace.codes.crystal.recovery.detector",
     "mace/recovery/detector.py", "mace/codes/crystal/recovery/detector.py"),
]
OLD_DOTTED = {m[0] for m in MOVES}
NEW_OF = {m[0]: m[1] for m in MOVES}
HAS_MAIN = {"mace.utils.dat_file_processor", "mace.utils.formula_extractor", "mace.utils.settings_extractor",
            "mace.utils.out_convergence", "mace.completion_checker", "mace.utils.property_extractor",
            "mace.recovery.detector"}


def _leaf(row):
    return row[0].rsplit(".", 1)[1]


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR", "MACE_HOME")}
    env.update(extra)
    return env


def _run(args, cwd, env=None, timeout=TIMEOUT):
    return subprocess.run([sys.executable, *args], cwd=str(cwd), env=_env() if env is None else env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)


def _code(code, cwd, env=None, isolated=False):
    r = _run((["-I"] if isolated else []) + ["-c", code], cwd, env)
    assert r.returncode == 0, r.stderr[-2500:]
    return r.stdout.strip().splitlines()


# --- 1. identity, both import orders -----------------------------------------------------------------
@pytest.mark.parametrize("order", ["old_first", "new_first"])
@pytest.mark.parametrize("row", MOVES, ids=[_leaf(m) for m in MOVES])
def test_old_path_is_the_moved_module(row, order, isolated_dir):
    old, new = row[0], row[1]
    parent, leaf = old.rsplit(".", 1)
    first = f"import {old} as a; import {new} as b" if order == "old_first" else f"import {new} as b; import {old} as a"
    code = (f"{first}\nassert a is b, (a, b)\n"
            f"from {parent} import {leaf} as c\nassert c is b\n"
            f"from {new.rsplit('.', 1)[0]} import {new.rsplit('.', 1)[1]} as d\nassert d is b\nprint('ok')")
    assert _code(code, isolated_dir, _env(PYTHONPATH=str(REPO_ROOT))) == ["ok"]


# --- 2. every name used through an old path resolves --------------------------------------------------
PRODUCT_PAIRS = """
mace.completion_checker:CALC_TYPE_TO_BUCKET
mace.completion_checker:COMPLETED_BUCKETS
mace.completion_checker:ERROR_DESCRIPTIONS
mace.completion_checker:ERROR_PATTERNS
mace.completion_checker:MACE_RUN_STOP_MARK
mace.completion_checker:categorize_output_file
mace.completion_checker:determine_completed_subtype
mace.completion_checker:find_slurm_job_id
mace.recovery.detector:CrystalErrorDetector
mace.utils.calc_detection:PROPERTY_CALC_TYPES
mace.utils.calc_detection:_CPHF_OUTPUT_LINE
mace.utils.calc_detection:_ELASTIC_OUTPUT_LINE
mace.utils.calc_detection:_EOS_OUTPUT_LINE
mace.utils.calc_detection:_OPT_OUTPUT_LINE
mace.utils.calc_detection:calc_type_from_filename
mace.utils.calc_detection:d12_calc_type
mace.utils.calc_detection:d3_calc_type
mace.utils.calc_detection:deck_records
mace.utils.calc_detection:deck_records_for
mace.utils.calc_detection:empty_cube_reason
mace.utils.calc_detection:is_band_output
mace.utils.calc_detection:is_charge_potential_output
mace.utils.calc_detection:is_cphf_output
mace.utils.calc_detection:is_doss_output
mace.utils.calc_detection:is_frequency_output
mace.utils.calc_detection:is_optimization_output
mace.utils.calc_detection:is_orbitals_molden_name
mace.utils.calc_detection:is_orbitals_output
mace.utils.calc_detection:is_spin_orbit_deck
mace.utils.calc_detection:is_transport_output
mace.utils.calc_detection:is_two_component_deck
mace.utils.calc_detection:is_two_component_output
mace.utils.calc_detection:is_two_component_run
mace.utils.calc_detection:mechanics_output_type
mace.utils.calc_detection:mechanics_reference_problem
mace.utils.calc_detection:mechanics_reference_text
mace.utils.calc_detection:missing_2c_matrix_note
mace.utils.calc_detection:orbitals_missing_reason
mace.utils.calc_detection:orbitals_molden_files
mace.utils.calc_detection:orbitals_root
mace.utils.calc_detection:set_orbitals_root
mace.utils.calc_detection:staged_2c_guess
mace.utils.calc_detection:two_component_guess
mace.utils.crystal_errors:ERROR_CLASSES
mace.utils.crystal_errors:ErrorClass
mace.utils.crystal_errors:bucket_patterns
mace.utils.crystal_errors:classify
mace.utils.dat_file_processor:DatFileProcessor
mace.utils.fermi_level:band_fermi
mace.utils.fermi_level:is_placeholder
mace.utils.fermi_level:run_fermi
mace.utils.fermi_level:scf_fermi
mace.utils.fermi_level:scf_parent_of_band_output
mace.utils.fermi_level:sibling_band_extents
mace.utils.fermi_level:sibling_property_runs
mace.utils.formula_extractor:extract_formula_from_d12
mace.utils.formula_extractor:extract_space_group_from_output
mace.utils.formula_extractor:material_info
mace.utils.formula_extractor:output_dimensionality
mace.utils.formula_extractor:update_materials_table_info
mace.utils.out_convergence:CONTEXT_DEFAULTS
mace.utils.out_convergence:DEFAULT_MAXCYCLE
mace.utils.out_convergence:DEFAULT_TOLDEE_OPT
mace.utils.out_convergence:DEFAULT_TOLDEE_SCF_OPT
mace.utils.out_convergence:DEFAULT_TOLDEE_SCF_SP
mace.utils.out_convergence:VERSION
mace.utils.out_convergence:energy_along_run
mace.utils.out_convergence:parse
mace.utils.out_convergence:scf_timeline
mace.utils.out_convergence:scfout_path
mace.utils.out_convergence:stop_sentence
mace.utils.property_extractor:CrystalPropertyExtractor
mace.utils.settings_extractor:extract_and_store_input_settings
mace.utils.settings_extractor:extract_input_settings
mace.utils.settings_extractor:query_calculation_settings
mace.utils.settings_extractor:stored_input_settings
mace.utils.transport_mesh:add_note
mace.utils.transport_mesh:cached_note
""".split()


def _files(roots):
    for r in roots:
        p = REPO_ROOT / r
        if r.endswith("**"):
            yield from sorted((REPO_ROOT / r[:-3]).rglob("*.py"))
        elif p.is_dir():
            yield from sorted(p.glob("*.py"))
        elif p.is_file():
            yield p


def _scan(paths):
    """{(old dotted, name): occurrences}: `from <old> import name` and `<alias>.name` for an alias bound by
    `from mace.utils import <leaf> as alias` / `import <old> as alias`."""
    pairs = {}
    for f in paths:
        try:
            tree = ast.parse(f.read_text(errors="replace"))
        except SyntaxError:
            continue
        alias = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 0:
                if n.module in OLD_DOTTED:
                    for a in n.names:
                        if a.name != "*":
                            pairs[(n.module, a.name)] = pairs.get((n.module, a.name), 0) + 1
                elif n.module in ("mace.utils", "mace"):
                    for a in n.names:
                        if f"{n.module}.{a.name}" in OLD_DOTTED:
                            alias.setdefault(a.asname or a.name, f"{n.module}.{a.name}")
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname and a.name in OLD_DOTTED:
                        alias.setdefault(a.asname, a.name)
        if alias:
            for n in ast.walk(tree):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias:
                    k = (alias[n.value.id], n.attr)
                    pairs[k] = pairs.get(k, 0) + 1
    return pairs


def test_every_name_read_through_an_old_path_resolves():
    prod = _scan(_files(["mace/**", "Crystal_d12", "Crystal_d3", "Plotting", "mace_cli"]))
    tst = _scan(_files(["tests/**"]))
    distinct = set(prod) | set(tst)
    occurrences = sum(prod.values()) + sum(tst.values())
    print(f"old-path names: {len(distinct)} distinct pairs, {occurrences} occurrences, "
          f"{len(prod)} in the product roots")
    assert len(distinct) >= 100
    # one-sided pin of the product pairs at the wave's base (c3ea0bd2; the crystal_errors and detector
    # pairs at the W13 base, where those two moved): a (module, name) pair not in
    # PRODUCT_PAIRS is refused (new code imports the moved module); a pair that is gone is welcome and
    # only printed. Pairs, not readers: another reader of an already-pinned pair is not caught here.
    # tests/** pairs must resolve but are not pinned
    prod_keys = {f"{m}:{n}" for m, n in prod}
    gone = sorted(set(PRODUCT_PAIRS) - prod_keys)
    if gone:
        print(f"old-path pairs no longer read by product code: {gone}")
    extra = sorted(prod_keys - set(PRODUCT_PAIRS))
    assert not extra, f"new product reader of an old path: import the moved module instead: {extra}"
    missing = [f"{m}.{n}" for m, n in sorted(distinct) if not hasattr(importlib.import_module(m), n)]
    assert not missing, missing


# --- 3. a patch through the old path reaches the moved code -------------------------------------------
def test_patch_through_the_old_path_reaches_the_moved_module(monkeypatch):
    from mace.codes.crystal.properties import fermi_level as moved
    assert importlib.import_module("mace.utils.fermi_level") is moved
    assert moved.is_placeholder(0.0) is False
    monkeypatch.setattr("mace.utils.fermi_level.is_placeholder", lambda v: True)
    assert moved.is_placeholder(0.0) is True
    monkeypatch.undo()
    assert moved.is_placeholder(0.0) is False


# --- 4. the mace_cli flat spelling --------------------------------------------------------------------
def test_flat_spelling_of_mace_cli_is_the_moved_module(isolated_dir):
    code = (f"import sys; sys.path[:0] = [{str(REPO_ROOT)!r}, {str(REPO_ROOT / 'mace')!r}]\n"
            "import utils.property_extractor as a, utils.out_convergence as b, completion_checker as c\n"
            "import mace.codes.crystal.properties.extractor as x, mace.codes.crystal.facts as y, "
            "mace.codes.crystal.classify as z\n"
            "assert a is x and b is y and c is z\nprint('ok')")
    assert _code(code, isolated_dir) == ["ok"]


# --- 5. flat copies in a job folder -------------------------------------------------------------------
FLAT = ("property_extractor", "formula_extractor", "settings_extractor", "dat_file_processor")


def test_flat_copies_import_the_moved_module(isolated_dir):
    from mace.utils.copy_dependencies import copy_dependencies
    copy_dependencies(str(isolated_dir))
    code = (f"import sys; sys.path[:0] = [{str(isolated_dir)!r}, {str(REPO_ROOT)!r}]\nimport importlib\n"
            + "".join(f"m = importlib.import_module({n!r}); n = importlib.import_module({NEW_OF['mace.utils.' + n]!r})\n"
                      f"assert m is n and n.__file__.startswith({str(CRYSTAL)!r}), (m, n)\n" for n in FLAT)
            + "print('ok')")
    assert _code(code, isolated_dir) == ["ok"]


def test_flat_copy_run_as_a_script_finds_mace_on_pythonpath(isolated_dir):
    from mace.utils.copy_dependencies import copy_dependencies
    copy_dependencies(str(isolated_dir))
    r = _run([str(isolated_dir / "settings_extractor.py"), "--help"], isolated_dir,
             _env(PYTHONPATH=str(REPO_ROOT), COLUMNS="80"))
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout.startswith("usage: settings_extractor.py"), r.stdout[:200]


# --- 6. the __file__-relative lines of the two moved modules -------------------------------------------
def _core_prop():
    from mace.core import calc_types
    return repr(tuple(k.name for k in calc_types.kinds(domains={"electronic"}) if k.stage == "properties"))


def _by_path(name, path):
    return ("import sys, importlib.util as u\n"
            f"s = u.spec_from_file_location({name!r}, {str(path)!r})\n"
            "m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            "print(repr(tuple(m.PROPERTY_CALC_TYPES))); print(m.is_spin_orbit_deck.__module__); "
            "print('mace' in sys.modules)")


def test_moved_calc_detection_loads_by_path_without_mace(isolated_dir):
    lines = _code(_by_path("_d", CRYSTAL / "detect.py"), isolated_dir, isolated=True)
    assert lines == [_core_prop(), "_d", "False"]


@pytest.mark.parametrize("name", ["_mace_calc_detection", "calc_detection"])
def test_old_calc_detection_loads_by_path_without_mace(isolated_dir, name):
    lines = _code(_by_path(name, REPO_ROOT / "mace" / "utils" / "calc_detection.py"), isolated_dir, isolated=True)
    assert lines == [_core_prop(), name, "False"]


def test_old_calc_detection_by_path_beside_a_stub_mace_package(isolated_dir):
    stub = isolated_dir / "stub"
    (stub / "mace").mkdir(parents=True)
    (stub / "mace" / "__init__.py").write_text("")
    work = isolated_dir / "cwd"
    work.mkdir()
    code = (f"import sys; sys.path.insert(0, {str(stub)!r})\n"
            + _by_path("_mace_calc_detection", REPO_ROOT / "mace" / "utils" / "calc_detection.py"))
    lines = _code(code, work, isolated=True)
    assert lines[0] == _core_prop() and lines[1] == "_mace_calc_detection"


# the old crystal_errors path loaded by file where `mace` cannot be imported (codes/crystal/classify.py falls back
# to `from utils import crystal_errors` when run as a script): the moved table is standard library only
def _errors_by_path(name, path):
    return ("import sys, importlib.util as u\n"
            f"s = u.spec_from_file_location({name!r}, {str(path)!r})\n"
            "m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            "print(repr(tuple(c.key for c in m.ERROR_CLASSES))); print(m.classify.__module__)\n"
            "print(m.classify('DISTANCE BETWEEN ATOMS 1 2 TOO SMALL\\n ERROR **** NEIGHB ****').key); "
            "print('mace' in sys.modules)")


@pytest.mark.parametrize("name", ["_mace_crystal_errors", "crystal_errors"])
def test_old_crystal_errors_loads_by_path_without_mace(isolated_dir, name):
    from mace.codes.crystal.recovery import crystal_errors as moved
    lines = _code(_errors_by_path(name, REPO_ROOT / "mace" / "utils" / "crystal_errors.py"), isolated_dir,
                  isolated=True)
    # "**** NEIGHB ****" is a pattern of the table's atoms_too_close class, and no class before it matches
    assert lines == [repr(tuple(c.key for c in moved.ERROR_CLASSES)), name, "atoms_too_close", "False"]


# the diamond TRANSPORT run of the example suite with its NEWK line made the SCF's IS 12; the note is the
# one mace.utils.transport_mesh printed at the wave's base (c3ea0bd2) in a fresh process
MESH_NOTE = ("the k mesh looks too coarse for transport: its NEWK mesh is IS 12, well below the Standard mesh "
             "of this cell (IS 48). Rerun the TRANSPORT deck with a finer mesh (mace opt2d3 --transport-k "
             "standard or fine)")


def _coarse_diamond_run(dest):
    import lzma
    src = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "TRANSPORT"
    dest.mkdir()
    for f in sorted(src.iterdir()):
        out = f.name[:-3] if f.name.endswith(".xz") else f.name
        (dest / out).write_bytes(lzma.decompress(f.read_bytes()) if f.name.endswith(".xz") else f.read_bytes())
    o = dest / "diamond_transport.out"
    t = o.read_text()
    a = "CAPPA:IS1 48;IS2 48;IS3 48"
    i = t.rindex(a)
    o.write_text(t[:i] + "CAPPA:IS1 12;IS2 12;IS3 12" + t[i + len(a):])
    return dest / "diamond_transport.SEEBECK.DAT"


def test_transport_mesh_finds_crystal_d3_in_a_fresh_process(isolated_dir):
    d3 = str(REPO_ROOT / "Crystal_d3")
    code = ("import sys\nimport mace.codes.crystal.properties.transport_mesh as t\n"
            f"assert {d3!r} not in sys.path\nC = t._d3_config()\n"
            "print(any(p.rstrip('/').endswith('Crystal_d3') for p in sys.path)); print(C.__file__)")
    lines = _code(code, isolated_dir, _env(PYTHONPATH=str(REPO_ROOT)))
    # 2026-11-04, P3M-A (orchestrator ruling S3): the Crystal_d3/d3_config.py stand-in resolves to the moved module;
    # since P3M-B (W20) transport_mesh imports the package module and puts no old folder on sys.path
    assert lines == ["False", str(REPO_ROOT / "mace" / "codes" / "crystal" / "d3" / "d3_config.py")]


def test_transport_mesh_note_appears_in_a_fresh_process(isolated_dir):
    seebeck = _coarse_diamond_run(isolated_dir / "run")
    code = ("from pathlib import Path\nimport mace.codes.crystal.properties.transport_mesh as t\n"
            f"print(repr(t.mesh_note(Path({str(seebeck)!r}))))")
    lines = _code(code, isolated_dir, _env(PYTHONPATH=str(REPO_ROOT)))
    assert lines == [repr(MESH_NOTE)]


# --- 7. script runs keep their name -----------------------------------------------------------------
USAGE = {
    "mace/utils/property_extractor.py": "Usage: mace analyze --extract-properties [-h] [--output-file OUTPUT_FILE]",
    "mace/completion_checker.py": "Usage: completion_checker.py [-h] [--directory DIR] [--recursive]",
    "mace/utils/out_convergence.py": "usage: mace analyze --convergence [-h] [--json] [--energy]",
    "mace/utils/settings_extractor.py": "usage: settings_extractor.py [-h] --input-file INPUT_FILE [--calc-id CALC_ID]",
}


@pytest.mark.parametrize("rel", sorted(USAGE))
def test_script_run_of_an_old_path_keeps_its_usage_line(rel):
    r = _run([rel, "--help"], REPO_ROOT, _env(COLUMNS="80"))
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout.splitlines()[0] == USAGE[rel], r.stdout[:300]


def _run_module_calls(path):
    out = []
    for n in ast.walk(ast.parse(Path(path).read_text())):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "run_module":
            kw = {k.arg: getattr(k.value, "value", None) for k in n.keywords}
            out.append((getattr(n.args[0], "value", None), kw.get("run_name")))
    return out


@pytest.mark.parametrize("row", MOVES, ids=[_leaf(m) for m in MOVES])
def test_only_modules_with_a_main_block_run_it_from_the_shim(row):
    calls = _run_module_calls(REPO_ROOT / row[2])
    if row[0] in HAS_MAIN:
        assert calls == [(row[1], "__main__")], calls
    else:
        assert calls == []


# --- 8. the new packages import alone ---------------------------------------------------------------
@pytest.mark.parametrize("pkg", ["mace.codes.crystal.properties", "mace.codes.crystal.calculations",
                                 "mace.codes.crystal.recovery"])
def test_new_packages_import_alone(pkg, isolated_dir):
    code = ("import sys\nimport mace.codes\nbase = set(sys.modules)\n"
            f"import {pkg}\n"
            "new = set(sys.modules) - base\n"
            f"ours = {{'mace.codes.crystal', {pkg!r}}}\n"
            "extra = sorted(m for m in new if m not in ours and m.split('.')[0] not in sys.stdlib_module_names)\n"
            "print(extra)")
    assert _code(code, isolated_dir, _env(PYTHONPATH=str(REPO_ROOT))) == ["[]"]
