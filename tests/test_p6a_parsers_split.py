"""P6-A: ``Crystal_d12/d12_parsers.py`` split into ``d12_deck_text.py``,
``d12_output_parser.py`` and ``d12_input_parser.py`` as pure moves.

Every name ``d12_parsers`` held at the W12 base is still importable from it and
is the same object; each moved body is the W12 base's, byte for byte; ``mace
opt2d12 --help`` and ``mace convert --help`` print the W12 base's bytes; a
``copy_dependencies`` flat copy with ``mace`` importable parses a deck and an output
as the W12 base did. A copy of ``Crystal_d12/`` without ``mace`` no longer imports
(decision 24: PS-A removed the load-by-path fallback).
"""
import ast
import contextlib
import hashlib
import importlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import typing
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
D12 = REPO_ROOT / "Crystal_d12"
if str(D12) not in sys.path:
    sys.path.insert(0, str(D12))

from mace.codes.crystal.d12 import d12_parsers  # noqa: E402

# Every module-level name of d12_parsers at the W12 base with ``mace`` importable
# (dunders left out), and where the re-imported ones come from.
REIMPORTED = {
    "re": "re",
    "Dict": "typing", "List": "typing", "Any": "typing", "Optional": "typing",
    "SPACEGROUP_SYMBOLS": "d12_constants", "SPACEGROUP_SYMBOL_TO_NUMBER": "d12_constants",
    "SPACEGROUP_ALTERNATIVES": "d12_constants", "MULTI_ORIGIN_SPACEGROUPS": "d12_constants",
    "OPTGEOM_TYPE_KEYWORDS": "d12_constants", "RHOMBOHEDRAL_SPACEGROUPS": "d12_constants",
    "crystal23_functional_keyword": "d12_constants", "mace_functional_name": "d12_constants",
    "CUSTOM_FUNCTIONAL": "d12_constants",
    "is_spin_orbit_deck": "soc_ecp", "is_two_component_deck": "soc_ecp",
    "is_two_component_output": "soc_ecp", "mechanics_output_type": "soc_ecp",
    "mechanics_reference_problem": "soc_ecp",
    "_dimensionality": "mace.codes.crystal.dimensionality",
    "_numbers": "mace.codes.crystal.numbers",
}
DEFINED = (
    "DIM_WORDS", "LOW_DIM_GROUPS", "DECK_GEOMETRY_KEYS", "DECK_TEXT_KEYS", "rotation_matrix_to_xyz",
    "STANDALONE_XC_TO_FUNCTIONAL", "XC_PAIR_TO_FUNCTIONAL", "CrystalOutputParser", "CrystalInputParser",
)

# sha256 of `inspect.getsource` at the W12 base (refactor oracle, `briefs/W12/README.md`)
# PB-SYM point groups (2026-11-19): CrystalOutputParser re-pinned; its source differs from the capture before
# (4abf8d29...) only by the MOLECULE entry of _LOW_DIM_GROUP_LINES (the output's "POINT  GROUP  N." line) with
# its two comment lines, the docstring of _extract_low_dim_group naming the point group, and the key
# "in_asymmetric_unit" (CRYSTAL's T/F column) with its two comment lines in a molecule's atom records.
# F456-201 (fb24d1e5e, round 212 item 3 a; class B2-ROHF-PARSER-PINS): both parsers re-pinned; the output parser
# gains only the read of "ALPHA-BETA ELECTRONS LOCKED TO" after "RESTRICTED OPEN SHELL" (7 lines, 35594d5f...
# before), the input parser only the ROHF keyword with its record (9 lines, 8200cebc... before)
SOURCE_SHA256 = {
    "CrystalOutputParser": "afe7785288130086a097bf28c9693ee9dd87e513bcc86a4a275d3eccd4e55b79",
    # 2026-11-04, P3M-A (orchestrator ruling S3): inspect.getsource of mace/codes/crystal/d12/d12_input_parser.py
    # at the move; it differs from the W12 base text (154a983c...) only by the codemod's two import rewrites
    # (`from d12_constants` -> `from .d12_constants`, `from d12_calc_elastic` -> `from .d12_calc_elastic`)
    # then CRY-KW1's reads (80bca51f: the EXTPRESS record; 688aba5d: the dispersion form, the FRAGMENT/FIXCOOR
    # and GCPAUTO records kept as written; 28ff8dc5... at P1's merge), one comment's words (the FRAGMENT read
    # cites decision M6 alone; 82f418b4...), MULPOPAN read as PPAN (manual p. 122; 632eb363...), then CRY-SET1a's
    # NODIRECT reads (38f05b4f, manual p. 123; pin CRY-SET1a-scf-direct; 8200cebc... at P2's merge):
    # FIX8's SCELPHONO rows read as the deck holds them (row 7, fc0f93e0a; cf771a16...), then
    # CRYSTAL23's FREQCALC keywords (f53551cbd): ANHAPES, VSCF and VCI are read; an older deck's THERMO block becomes
    # its temperature or pressure range, and its IR, RAMAN or ALL record is skipped:
    # inspect.getsource now
    "CrystalInputParser": "8c76d423f27fbaa52591906a89382ff1a1b9df078a35e9e592f2099c10d6b9eb",
    "rotation_matrix_to_xyz": "eecfb067ad11cf2a7bf27638f0d5f31680ba6084936c0e364101daebaaaa6e43",
}

# sha256 of each module-level statement's `ast.get_source_segment` at the W12 base
# (refactor oracle, `briefs/W12/README.md`; the dimensionality/numbers import's load-by-path fallback, pinned
# here as "<try>" until PS-A, is gone: decision 24)
# PB-SYM point groups (2026-11-19): LOW_DIM_GROUPS re-pinned; the statement differs from the capture before
# (d1ce8122...) only by the entry "MOLECULE": ("point_group", 47) on a second line
SEGMENT_SHA256 = {
    "DIM_WORDS": "8f5f0f4f2e0fc275893ff2e199d3a26a35542ef2449ac8ab599b643e97c333c7",
    "LOW_DIM_GROUPS": "ca88ba1a1a1a38efce7ef963116373d2725bbf05544ceb1e91f1a06b7e6f96ae",
    "DECK_GEOMETRY_KEYS": "a21cd481afabef90e3f38b10b27618e4102704515788759b18e6711116c39844",
    "DECK_TEXT_KEYS": "b60e10ba799f4899e91519b26dd82aacca4d30a56085d2df9c09fcb475dd299f",
    "STANDALONE_XC_TO_FUNCTIONAL": "07a19c06d3c77920707582750374479f906f46196c6c798de269b9f3408947c4",
    "XC_PAIR_TO_FUNCTIONAL": "99e2f36b16d87188693d7a55ce8853c21c55b78d13beb3d6b194df05409b25e0",
}

# sha256 of `COLUMNS=80 mace_cli <command> --help` stdout at the W12 base, the same bytes
# under CPython 3.11 and 3.12 (refactor oracle, `briefs/W12/README.md`)
# P3M-B (W20, listed change P3M-B-help-paths): both re-pinned to the base bytes with one substitution,
# Crystal_d12/README.md -> mace/codes/crystal/d12/README.md (convert: the bytes before the "Other codes:" block;
# cmp of the head capture against sed of the c6fbd8d4 capture: equal)
# FIX-W20C (listed change FIX-W20C-flag-spellings, round 70 Q9 a): convert re-pinned to its hyphen-form help
# (--cif-dir, --output-dir, --save-options, --options-file in the usage, options and examples, and one line that the
# underscore spelling reads too); opt2d12 unchanged (both spellings read without a second option string)
# FIX-P3 (QE-MAG's --atomspin, new in 1.1.7): convert re-pinned; the bytes before "Other codes:" differ from the F_P2
# capture only by "[--atomspin SITE=SPIN]" joining the usage block and the option's own five lines (diff of the
# 5dd6806b and 6624b379 captures; first changed at the QE-MAG merge 104453e2e, by the barrier's sweep); opt2d12
# unchanged
# FIX-P3r-b (--rejoin and --rejoin-margin, new in 1.1.7): convert re-pinned; the bytes before "Other codes:" differ
# from the FIX-P3 capture (fc80a6a2...) only by "[--rejoin {touching,nearest,off}]" and "[--rejoin-margin ANGSTROM]"
# joining the usage block and the group "atoms across a cell boundary" with the two options' eleven lines (diff of
# the 7010cdb44 capture and this one); opt2d12 unchanged
# PB-SYM (--nonstandard-setting, new in 1.2.0): convert re-pinned; the bytes before "Other codes:" differ from the
# FIX-P3r-b capture (a52ecf48...) only by "[--nonstandard-setting {standardize,refuse}]" joining the usage block and
# the group "a CIF in a non-standard setting" with the option's six lines; opt2d12 unchanged
# PB-SYM point groups (--low-dim-symmetry and --point-group, new in 1.2.0; 2026-11-19): convert re-pinned; the
# bytes before "Other codes:" differ from the capture before (d34ca664...) only by the usage line
# "[--low-dim-symmetry {auto,none}] [--point-group N]" and the group "the symmetry of a molecule" with the two
# options' fourteen lines; opt2d12 unchanged
# PB-SYM rod groups (2026-11-19): convert re-pinned; the bytes before "Other codes:" differ from the capture before
# (5f55f982...) only by the group's title and description ("the symmetry of a molecule or chain", "... and POLYMER
# decks (then none)") and the seven lines of --low-dim-symmetry's help naming chains, rod groups and a chain's
# frequency deck; opt2d12 unchanged
# PB-SYM-b2 (class SYM-H2, V1-P456): convert re-pinned; the help gains --cif-setting and its lines only
# UXR2-y: convert re-pinned; the help gains --layer-group N, --rod-group N and --explain-defaults and their lines
# UXR2-DIM1: convert re-pinned; the help gains --dimensionality 0|1|2|3 and its lines
# UXR2-s: convert re-pinned; the "Other codes" block after the help is now the --code option's own help
# MAG-c: convert re-pinned; the help gains the nine --magnetic-* flags and their group "magnetic order" only
# NAMES-d2: convert re-pinned; the help gains --name FILE=NAME and --preview and their lines only
# help form ("Usage:", short placeholders, sentence-case group titles, wrapping at 79): re-pinned, the parser unchanged
# the spin lock's option (--magnetic-lock-cycles CYCLES, new in 1.2.0): convert re-pinned; its help gains its lines
HELP_SHA256 = {
    "opt2d12": "f804ce5e02668047f438869f8bd3197b92d42d87662aea91480902d2ccc64e0b",
    "convert": "66dd3a679008e0ea408fcf4e7386a7ff56407dd906cc2a97b6d5de2ac4df658d",
}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env["COLUMNS"] = "80"
    return env


def _source_of(where, name):
    if where == "re":
        return re
    if where == "typing":
        return getattr(typing, name)
    if where.startswith("mace."):
        return importlib.import_module(where)
    return getattr(importlib.import_module(where), name)


# -- 1. the same objects ------------------------------------------------------------------------------------

def test_every_base_name_is_still_there():
    names = sorted(n for n in dir(d12_parsers) if not (n.startswith("__") and n.endswith("__")))
    assert names == sorted(set(REIMPORTED) | set(DEFINED))


@pytest.mark.parametrize("name", sorted(REIMPORTED))
def test_reimported_names_are_the_same_objects(name):
    assert getattr(d12_parsers, name) is _source_of(REIMPORTED[name], name)


MOVED = {
    "d12_deck_text": ("_dimensionality", "_numbers", "DIM_WORDS", "LOW_DIM_GROUPS", "DECK_GEOMETRY_KEYS",
                      "DECK_TEXT_KEYS", "rotation_matrix_to_xyz", "STANDALONE_XC_TO_FUNCTIONAL",
                      "XC_PAIR_TO_FUNCTIONAL"),
    "d12_output_parser": ("CrystalOutputParser",),
    "d12_input_parser": ("CrystalInputParser",),
}


def test_moved_names_are_the_new_modules_objects():
    assert sorted(n for names in MOVED.values() for n in names) == sorted(
        set(DEFINED) | {"_dimensionality", "_numbers"})
    for module, names in MOVED.items():
        mod = importlib.import_module(module)
        for name in names:
            assert getattr(d12_parsers, name) is getattr(mod, name), (module, name)
    # the moved modules (2026-11-04, P3M-A, orchestrator ruling S3: the bare names are stand-ins of these)
    assert d12_parsers.CrystalOutputParser.__module__ == "mace.codes.crystal.d12.d12_output_parser"
    assert d12_parsers.CrystalInputParser.__module__ == "mace.codes.crystal.d12.d12_input_parser"


def test_new_modules_import_only_the_standard_library_and_siblings():
    siblings = {p.stem for p in D12.glob("*.py")}
    for module in MOVED:
        tree = ast.parse((D12 / (module + ".py")).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module.split(".")[0]]
            else:
                continue
            for name in mods:
                assert name in siblings or name == "mace" or name in sys.stdlib_module_names, (module, name)


# -- 2. bodies moved, not changed ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(SOURCE_SHA256))
def test_moved_body_is_the_base_source(name):
    assert _sha(inspect.getsource(getattr(d12_parsers, name))) == SOURCE_SHA256[name]


def _segments():
    seg = {}
    pkg = REPO_ROOT / "mace" / "codes" / "crystal" / "d12"   # the moved files (2026-11-04, P3M-A, ruling S3)
    for path in (pkg / "d12_parsers.py", pkg / "d12_deck_text.py"):
        if not path.exists():
            continue
        src = path.read_text(encoding="utf-8")
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                key = node.targets[0].id
            else:
                continue
            if key in SEGMENT_SHA256:
                seg.setdefault(key, []).append((path.name, _sha(ast.get_source_segment(src, node))))
    return seg


def test_module_level_statements_are_the_base_text():
    seg = _segments()
    assert sorted(seg) == sorted(SEGMENT_SHA256)
    for key, found in seg.items():
        assert len(found) == 1, (key, found)
        assert found[0][1] == SEGMENT_SHA256[key], (key, found[0][0])


# -- 3. standalone and flat copy ---------------------------------------------------------------------------

# sha256 of json.dumps({"d12": CrystalInputParser(dia_opt.d12).parse(), "out": CrystalOutputParser(dia_opt.out)
# .parse()}, sort_keys=True) at the W12 base, standalone and flat copy alike, CPython 3.11 and 3.12
# (refactor oracle, `briefs/W12/README.md`)
PARSED_SHA256 = "cc7db50aba986a16742e88c0dcc1bbc452372d79464ae4c7dafd8f8ad9c9e2c0"
FIXTURES = REPO_ROOT / "tests" / "data" / "existing_calcs"

PARSE = (
    "import json, sys\n"
    "sys.path[:0] = sys.argv[3:]\n"
    "import d12_parsers\n"
    "inp = d12_parsers.CrystalInputParser(sys.argv[1]).parse()\n"
    "out = d12_parsers.CrystalOutputParser(sys.argv[2]).parse()\n"
    "print(json.dumps({'mace': 'mace' in sys.modules, 'd12': inp, 'out': out}, sort_keys=True, default=repr))\n")


def _parse(tmp, *path):
    fx = tmp / "fixtures"
    fx.mkdir()
    for name in ("dia_opt.d12", "dia_opt.out"):
        shutil.copy2(FIXTURES / name, fx / name)
    r = subprocess.run([sys.executable, "-I", "-c", PARSE, str(fx / "dia_opt.d12"), str(fx / "dia_opt.out"),
                        *map(str, path)], cwd=str(tmp), env=_env(), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1].replace(str(fx), "<fixtures>"))
    parsed = _sha(json.dumps({"d12": got["d12"], "out": got["out"]}, sort_keys=True))
    return got["mace"], parsed, got


def test_standalone_copy_without_mace_does_not_import(tmp_path):
    # decision 24: d12_deck_text imports mace.codes.crystal plainly; d12_parsers is a library module and does
    # not bootstrap, so a copy of Crystal_d12/ beside the two reader files (no mace package) stops at the import
    root = tmp_path / "standalone"
    shutil.copytree(D12, root / "Crystal_d12", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "mace" / "codes" / "crystal").mkdir(parents=True)
    for name in ("dimensionality.py", "numbers.py"):
        shutil.copy2(REPO_ROOT / "mace" / "codes" / "crystal" / name, root / "mace" / "codes" / "crystal" / name)
    r = subprocess.run([sys.executable, "-I", "-c", PARSE, "-", "-", str(root / "Crystal_d12")], cwd=str(tmp_path),
                       env=_env(), capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and r.stdout == "", r.stdout
    assert "ModuleNotFoundError: No module named 'mace'" in r.stderr, r.stderr


def test_flat_copy_parses_as_the_base(tmp_path):
    from mace.utils.copy_dependencies import copy_dependencies
    flat = tmp_path / "flat"
    flat.mkdir()
    with contextlib.redirect_stdout(io.StringIO()):
        copy_dependencies(str(flat))
    for module in ("d12_parsers", *MOVED):
        assert (flat / (module + ".py")).is_file(), module
    mace_loaded, parsed, _got = _parse(tmp_path, flat, REPO_ROOT)
    assert mace_loaded is True
    assert parsed == PARSED_SHA256


# -- 4. through mace_cli -----------------------------------------------------------------------------------

@pytest.mark.parametrize("command", sorted(HELP_SHA256))
def test_help_is_the_base_bytes(command, tmp_path):
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        pytest.skip("argparse's help layout was measured on 3.11 and 3.12")
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), command, "--help"], cwd=str(tmp_path),
                       env=_env(), capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    base = r.stdout
    if command == "convert":
        # the page lists `--code` with every code but the default (QL-H1b's "Other codes" block, REV-W18 finding 4,
        # is the option's own help since UXR2-s: the whole page is pinned)
        from mace import codes
        assert b"--code {" in base, base.decode(errors="replace")
        default = codes.code_or_default(None)
        for name in codes.names():
            if name != default:
                assert name.encode() in base, (name, base.decode(errors="replace"))
    assert hashlib.sha256(base).hexdigest() == HELP_SHA256[command], r.stdout.decode(errors="replace")
