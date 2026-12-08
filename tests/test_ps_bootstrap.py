"""PS-A: the entry scripts of Crystal_d12/ and Crystal_d3/ find the MACE package through ``_mace_path``.

Decision 24 (SPEC_1_1_7.md, 2026-10-28) dropped the standalone requirement: the scripts import ``mace``
plainly, and each of the six entry scripts imports ``_mace_path`` before anything that imports ``mace``.
Launches, each a subprocess with PYTHONPATH and MACE_HOME unset unless named:
  (a) the repository layout, cwd outside it: ``--help`` prints the W14 base's bytes;
  (b) a copy_dependencies flat copy with only MACE_HOME: the same bytes;
  (c) the flat copy with neither: exit status 2 and the one line;
  (d) another package named ``mace`` (a stand-in without mace/queue/) ahead on sys.path: MACE is used;
  (e) that stand-in already imported: exit status 2 and the line naming it;
  (f) Crystal_d12/_mace_path.py and Crystal_d3/_mace_path.py are one file (a recorded twin);
  (g) ``_mace_path`` imports only os and sys.
"""
import ast
import contextlib
import hashlib
import io
import os
import subprocess
import sys

import pytest

from helpers import REPO_ROOT, new_isolated_dir

ENTRY_SCRIPTS = ("Crystal_d12/CRYSTALOptToD12.py", "Crystal_d12/CrystalOutToCif.py", "Crystal_d12/NewCifToD12.py",
                 "Crystal_d12/ion_charges.py", "Crystal_d3/CRYSTALOptToD3.py", "Crystal_d3/seekpath_interface.py")
# copy_dependencies copies five of them (CrystalOutToCif.py is not in its list, which is frozen: decision 42)
FLAT_SCRIPTS = tuple(s for s in ENTRY_SCRIPTS if not s.endswith("CrystalOutToCif.py"))

# the line phases/PS.md (task 2) specifies, and its variant for a loaded package of the same name
NOT_FOUND = "MACE package not found: run this script through 'mace', or set MACE_HOME to the MACE install"
OTHER_MACE = NOT_FOUND + " (another package named mace is loaded)"

# sha256 of `COLUMNS=80 python <script> --help` stdout at the W14 base, repository layout, PYTHONPATH unset
# (refactor oracle; PS-0 audit W1: the same bytes under CPython 3.11 and 3.12, exit status 0 for all six;
# seekpath_interface.py reads "--help" as an output file name)
# P3M-B (W20, listed change P3M-B-help-paths): CRYSTALOptToD12, NewCifToD12 and ion_charges re-pinned to the
# base bytes with one substitution, Crystal_d12/README.md -> mace/codes/crystal/d12/README.md (cmp of the head
# capture against sed of the c6fbd8d4 capture: equal)
# FIX-W20 C (ae19361b, round 70 Q9 a): NewCifToD12 re-pinned; its help shows the hyphen form of --cif-dir,
# --output-dir, --save-options and --options-file (usage, options, examples) and adds the line "Every multi-word
# flag also reads with underscores in place of its hyphens."; nothing else moved (diff against the 92f0f5dd
# capture; the same bytes under py312, ci311 and popt)
# FIX-P3 (QE-MAG's --atomspin, new in 1.1.7): NewCifToD12 re-pinned; its help differs from the F_P2 capture only by
# "[--atomspin SITE=SPIN]" joining the usage block and the option's own five lines (diff of the 5dd6806b and
# 6624b379 captures; first changed at the QE-MAG merge 104453e2e, by the barrier's sweep); test_moved_crystal_scripts
# reads this pin too
# FIX-P3r-b (--rejoin and --rejoin-margin, new in 1.1.7): NewCifToD12 re-pinned; its help differs from the FIX-P3
# capture (c441b2b9...) only by "[--rejoin {touching,nearest,off}]" and "[--rejoin-margin ANGSTROM]" joining the
# usage block and the group "atoms across a cell boundary" with the two options' eleven lines (diff of the
# 7010cdb44 capture and this one)
# PB-SYM (--nonstandard-setting, new in 1.2.0): NewCifToD12 re-pinned; its help differs from the FIX-P3r-b capture
# (f343a0f1...) only by "[--nonstandard-setting {standardize,refuse}]" joining the usage block and the group
# "a CIF in a non-standard setting" with the option's six lines
# PB-SYM point groups (--low-dim-symmetry and --point-group, new in 1.2.0; 2026-11-19): NewCifToD12 re-pinned; its
# help differs from the capture before (141cfee7...) only by the usage line "[--low-dim-symmetry {auto,none}]
# [--point-group N]" and the group "the symmetry of a molecule" with the two options' fourteen lines
# PB-SYM rod groups (2026-11-19): NewCifToD12 re-pinned; its help differs from the capture before (3adf617c...)
# only by the group's title and description ("the symmetry of a molecule or chain", "... and POLYMER decks (then
# none)") and the seven lines of --low-dim-symmetry's help naming chains, rod groups and a chain's frequency deck
# V1-P456 re-records: NewCifToD12 (class SYM-H2b: PB-SYM-b2's --cif-setting and its lines); CRYSTALOptToD3 (class
# HB-D3: --calc-type gains COOP, XFAC and SPOLBP, with --density-question and --reference and their lines; no
# existing option's text or default changed)
# Fix round P456 re-records (accepted at V1, 2026-11-21): CRYSTALOptToD12 (--atomspin ATOM=SPIN, AS-F; and
# --freq-rod-group {none,keep}, K2-HELP), NewCifToD12 (--freq-rod-group, K2-HELP), CRYSTALOptToD3 (--reference's
# "lambda = 0" now "λ = 0", L2-LAMBDA-TEXT); no other line of the three helps moved
# UXR2-y re-records: NewCifToD12 (--layer-group N, --rod-group N, --explain-defaults and their lines),
# CrystalOutToCif and CRYSTALOptToD3 (an example per calculation type, --calc-type TYPE, no blank last line)
# UXR2-DIM1 re-records: NewCifToD12 (--dimensionality 0|1|2|3 and its lines)
# UXR2-s re-records: NewCifToD12 (--code {qe,lammps} and its lines: the "Other codes" block is the option's help)
# MAG-c re-records: NewCifToD12 (the nine --magnetic-* flags and their group "magnetic order" only)
# NAMES-d2 re-records: NewCifToD12 (--name FILE=NAME, --preview and their lines only)
# help form ("Usage:", short placeholders, sentence-case group titles, wrapping at 79): re-pinned, the parser unchanged
# the spin lock's option (--magnetic-lock-cycles CYCLES, new in 1.2.0): NewCifToD12 re-pinned; its help gains its lines
HELP_SHA256 = {
    "Crystal_d12/CRYSTALOptToD12.py": "3270c8a3f864b00b8f73fd548c24aa7788896eb15cf2ca54fac5fd6c2f7546cc",
    "Crystal_d12/CrystalOutToCif.py": "b8fbe623c9fac0b1ed7c40f1ffc10681a898dd91eafe498ae5e2f03ff8b108cf",
    "Crystal_d12/NewCifToD12.py": "9b1328913be93e6b331b0848ef62f25ca76609acedd80823c92d9ae707844221",
    "Crystal_d12/ion_charges.py": "f1c4026bac52047ced303ec5e13e96268a07ab5d9233298d641d2dd90e7373cb",
    "Crystal_d3/CRYSTALOptToD3.py": "9c70141fe035b7e7b8da73bf0d652861f2e0ca371a7acf769f8742ad0ebd60a4",
    "Crystal_d3/seekpath_interface.py": "5aec681a17d18ca75fe2681c09f522312fe8a0fe4c5d8432b3026c7a2c19133c",
}


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM")}
    env["COLUMNS"] = "80"
    env.update(extra)
    return env


def _run(argv, cwd, **extra):
    return subprocess.run([sys.executable, *map(str, argv)], cwd=str(cwd), env=_env(**extra), capture_output=True,
                          timeout=180)


def _help_layout_measured():
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        pytest.skip("argparse's help layout was measured on 3.11 and 3.12")


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    """A copy_dependencies flat copy in a folder whose parent holds nothing else (no mace/ beside it)."""
    from mace.utils.copy_dependencies import copy_dependencies
    folder = new_isolated_dir(tmp_path_factory.mktemp("ps_flat"), "job")
    with contextlib.redirect_stdout(io.StringIO()):
        copy_dependencies(str(folder))
    return folder


@pytest.fixture
def stand_in(tmp_path):
    """A package named mace that is not MACE (as mace-torch would be): mace/__init__.py and nothing else."""
    root = new_isolated_dir(tmp_path, "stand_in")
    (root / "mace").mkdir()
    (root / "mace" / "__init__.py").write_text("")
    return root


@pytest.mark.parametrize("script", ENTRY_SCRIPTS)
def test_a_repo_layout_prints_the_base_help(script, isolated_dir):
    _help_layout_measured()
    r = _run([REPO_ROOT / script, "--help"], isolated_dir)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert hashlib.sha256(r.stdout).hexdigest() == HELP_SHA256[script], r.stdout.decode(errors="replace")
    assert NOT_FOUND.encode() not in r.stderr


# At the W14 base a flat copy of CRYSTALOptToD12.py, NewCifToD12.py or CRYSTALOptToD3.py stopped with
# FileNotFoundError (the by-path load looked for mace/ beside the copy's folder) with or without MACE_HOME
# (PS-0 audit W1); with _mace_path.py copied beside them, MACE_HOME is enough
@pytest.mark.parametrize("script", FLAT_SCRIPTS)
def test_b_flat_copy_with_mace_home_prints_the_base_help(script, flat, isolated_dir):
    _help_layout_measured()
    r = _run([flat / script.split("/")[1], "--help"], isolated_dir, MACE_HOME=str(REPO_ROOT))
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert hashlib.sha256(r.stdout).hexdigest() == HELP_SHA256[script], r.stdout.decode(errors="replace")


@pytest.mark.parametrize("script", FLAT_SCRIPTS)
def test_c_flat_copy_without_mace_exits_2_with_one_line(script, flat, isolated_dir):
    r = _run([flat / script.split("/")[1], "--help"], isolated_dir)
    assert (r.returncode, r.stdout, r.stderr.decode()) == (2, b"", NOT_FOUND + "\n")


def test_c_the_flat_copy_holds_one_bootstrap(flat):
    assert (flat / "_mace_path.py").read_bytes() == (REPO_ROOT / "Crystal_d12" / "_mace_path.py").read_bytes()


@pytest.mark.parametrize("script", ("Crystal_d12/CRYSTALOptToD12.py", "Crystal_d3/CRYSTALOptToD3.py"))
def test_d_another_mace_ahead_on_the_path_is_passed_over(script, stand_in, isolated_dir):
    _help_layout_measured()
    r = _run([REPO_ROOT / script, "--help"], isolated_dir, PYTHONPATH=str(stand_in))
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert hashlib.sha256(r.stdout).hexdigest() == HELP_SHA256[script]


def test_d_mace_found_is_the_repositorys(stand_in, isolated_dir):
    code = "import sys; sys.path.insert(0, sys.argv[1]); import _mace_path, mace; print(mace.__file__)"
    r = _run(["-c", code, REPO_ROOT / "Crystal_d3"], isolated_dir, PYTHONPATH=str(stand_in))
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert os.path.realpath(r.stdout.decode().strip()) == os.path.realpath(REPO_ROOT / "mace" / "__init__.py")


@pytest.mark.parametrize("script", ("Crystal_d12/NewCifToD12.py", "Crystal_d3/CRYSTALOptToD3.py"))
def test_e_another_mace_already_imported_exits_2(script, stand_in, isolated_dir):
    path = REPO_ROOT / script
    code = ("import runpy, sys\nsys.path.insert(0, sys.argv[1])\nimport mace\nsys.path.insert(0, sys.argv[2])\n"
            "sys.argv = [sys.argv[3], '--help']\nrunpy.run_path(sys.argv[0], run_name='__main__')\n")
    r = _run(["-c", code, stand_in, path.parent, path], isolated_dir)
    assert (r.returncode, r.stdout, r.stderr.decode()) == (2, b"", OTHER_MACE + "\n")


def test_f_the_two_bootstraps_are_one_file():
    d12, d3 = (REPO_ROOT / d / "_mace_path.py" for d in ("Crystal_d12", "Crystal_d3"))
    assert d12.read_bytes() == d3.read_bytes()
    assert b"\r" not in d12.read_bytes()


def test_g_the_bootstrap_imports_only_os_and_sys():
    tree = ast.parse((REPO_ROOT / "Crystal_d12" / "_mace_path.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add("." * node.level + (node.module or ""))
    assert names == {"os", "sys"}


def test_each_entry_script_bootstraps_before_any_mace_import():
    """`import _mace_path` is a module-level import of each entry script, ahead of every import of a sibling
    module or of mace (the sibling modules import mace themselves)."""
    for script in ENTRY_SCRIPTS:
        tree = ast.parse((REPO_ROOT / script).read_text(encoding="utf-8"))
        imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.Try))]
        first = next(i for i, n in enumerate(imports)
                     if isinstance(n, ast.Import) and [a.name for a in n.names] == ["_mace_path"])
        for node in imports[:first]:
            assert isinstance(node, (ast.Import, ast.ImportFrom)), (script, node.lineno)
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert all(m.split(".")[0] in sys.stdlib_module_names or m == "numpy" for m in mods), (script, mods)
