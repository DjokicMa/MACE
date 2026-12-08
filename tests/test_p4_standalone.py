"""P4-C4: the frozen scripts' readers answer as the one CRYSTAL reader (decisions 23, 24; ruling 4b).

The script readers (`Crystal_d12/d12_parsers.py`, `Crystal_d3/{d3_kpoints,d3_bz,CRYSTALOptToD3,
d3_interactive}.py`) call `mace/codes/crystal/dimensionality.py` behind their signatures, imported plainly
(PS-A removed the by-path fallback, decision 24); `mace/codes/crystal/numbers.py` reads CRYSTAL's Fortran exponent
(`-3.27-101`) for the CIF converter and the optimization-restart reader.

Truth: the one reader (`dimensionality.from_text` / `of_output`, i.e. `CrystalBackend().dimensionality_of`)
on the P4-C0 fixtures, every examples/suite output and (when present) every test/ output. The readers'
$BASE rules (c2060029) are copied below as `_old_*`, so each part also counts the verdicts that changed;
the counts are the step-0 measurement (P4-C4 handoff).
"""
import contextlib
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import pytest

from mace.codes.crystal import dimensionality as dim
from mace.codes.crystal import numbers

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DATA = HERE / "data" / "crystal_dimensionality"
FIXTURES = sorted(k for k in json.loads((DATA / "SOURCES.json").read_text()) if not k.startswith("_"))
CORPUS_FLOOR = 700
WORDS = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}
AG2S = "SP/Ag2S_mp-2025704_sg11_sym_CRYSTAL_OPT_symm_PBE-D3_full.basis.triplezeta_opt_B3LYP-D3-D3_optimized_sp_B3LYP-D3-D3_optimized.out"

# Step 0 at $BASE (c2060029): files where each script reader's verdict differs from the one reader's;
# after P4-C4 none differs, so these are the changed verdicts. Every suite and corpus one is a
# properties output (BAND, DOSS, TRANSPORT, CHARGE+POTENTIAL, ORBITALS) whose 500 A cell shows a slab
# (2) or a polymer (1); on the fixtures, the edited runs (SLABCUT, CLUSTER, NANOTUBE) and the SLABCUT DOSS.
# The suite's counts grow with CRY-PROP-a's and -b's 2D and 1D properties outputs (V1-P456: 15/10 -> 29/17).
CHANGED = {
    "fixtures": {"parser": 6, "kp_dim": 6, "is_slab": 5, "optd3": 6, "slab_test": 5, "bz": 2, "final": 0},
    "suite": {"parser": 29, "kp_dim": 29, "is_slab": 17, "optd3": 29, "slab_test": 17, "bz": 0, "final": 0},
    "corpus": {"parser": 18, "kp_dim": 18, "is_slab": 18, "optd3": 18, "slab_test": 18, "bz": 0, "final": 0},
}


@pytest.fixture(autouse=True)
def _fresh_cache():
    dim.clear_cache()
    yield
    dim.clear_cache()


def _corpus_root():
    from helpers import CORPUS
    files = sorted(CORPUS.glob("*/*.out")) if CORPUS.is_dir() else []
    if not files:
        pytest.skip("test/ corpus not present")
    assert len(files) >= CORPUS_FLOOR, "only %d corpus outputs: is test/ mounted?" % len(files)
    return CORPUS, files


@pytest.fixture(scope="module")
def suite_outputs(tmp_path_factory):
    from mace.examples_suite import copy_suite
    dest = tmp_path_factory.mktemp("suite") / "s"
    copy_suite(dest, hydrated=True)
    files = sorted(dest.rglob("*.out"))
    assert files
    return files


# -- the $BASE rules (c2060029), copied as they were ---------------------------------------------------

def _old_parser(lines):
    """d12_parsers.CrystalOutputParser._extract_dimensionality at $BASE (both passes)."""
    for line in lines:
        u = line.upper()
        if "SLAB CALCULATION" in u:
            return "SLAB"
        elif "POLYMER CALCULATION" in u:
            return "POLYMER"
        elif "MOLECULAR CALCULATION" in u or "MOLECULE CALCULATION" in u:
            return "MOLECULE"
        elif "CRYSTAL CALCULATION" in u:
            return "CRYSTAL"
    return _second_pass(lines)


def _second_pass(lines):
    """Its second pass (kept unchanged after P4-C4, for an output the reader has no answer for)."""
    value = None
    for i, line in enumerate(lines):
        if "CRYSTAL - SCF" in line and value is None:
            value = "CRYSTAL"
        if "*                               CRYSTAL" in line:
            for j in range(i, min(i + 10, len(lines))):
                if "CRYSTAL - PROPERTIES OF THE CRYSTALLINE STATE" in lines[j]:
                    value = value or "CRYSTAL"
                    break
                elif "SLAB" in lines[j] and "CALCULATION" not in lines[j]:
                    value = value or "SLAB"
                    break
                elif "POLYMER" in lines[j]:
                    value = value or "POLYMER"
                    break
                elif "MOLECULE" in lines[j]:
                    value = value or "MOLECULE"
                    break
    return value or "CRYSTAL"


def _old_kp_dim(content):
    """d3_kpoints.output_dimensionality at $BASE."""
    if 'SLAB CALCULATION' in content or 'SLAB GROUP' in content:
        return 2
    if 'POLYMER CALCULATION' in content or 'HELIX CALCULATION' in content:
        return 1
    if 'MOLECULAR CALCULATION' in content:
        return 0
    return 3


def _old_is_slab(content):
    """d3_kpoints.is_slab_output and d3_interactive's slab test at $BASE."""
    return 'SLAB CALCULATION' in content or 'SLAB GROUP' in content


def _old_optd3(content):
    """CRYSTALOptToD3's structure-info reader at $BASE (default 3)."""
    if 'SLAB CALCULATION' in content or 'SLAB GROUP' in content:
        return 2
    if 'POLYMER CALCULATION' in content:
        return 1
    if 'MOLECULAR CALCULATION' in content:
        return 0
    return 3


def _old_dim_of(cell, d):
    """d3_bz._dim_of at $BASE."""
    if d == 3:
        lengths = [math.sqrt(sum(x * x for x in row)) for row in cell]
        n = sum(1 for x in lengths if x < 499.0)
        if n < 3 and all(x >= 499.0 for x in lengths[n:]):
            return n
    return d


def _old_from_cell(text):
    """dimensionality._from_cell at $BASE."""
    m = dim.CELL.search(text)
    if not m:
        return None
    try:
        b, c = (float(m.group(i)) for i in (2, 3))
    except ValueError:
        return None
    return 1 if b == 500.0 and c == 500.0 else 2 if c == 500.0 else 3


# -- the readers as their callers call them -------------------------------------------------------------

def _quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def _optd3_dim(path):
    from mace.codes.crystal.d3.CRYSTALOptToD3 import D3Generator
    return _quiet(D3Generator._parse_output_file,
                  types.SimpleNamespace(input_file=Path(path), base_name="x"))["dimensionality"]


def _final_dim(lines):
    from mace.codes.crystal.d3 import d3_kpoints as K
    if K._geometry_blocks is None:
        return None
    block, _ = K.select_geometry_block(K._geometry_blocks(lines), lines)
    return None if block is None else K._final_dimensionality(lines, block["line"])


def _bz(path):
    from mace.codes.crystal.d3 import d3_bz
    try:
        return _quiet(d3_bz.structure_of, str(path))
    except ImportError:             # seekpath_interface needs seekpath
        return "no seekpath"


def _sweep(label, files):
    """Each P4-C4 reader equals the one reader (in its form and default) on every file; the counts of
    verdicts that changed from the $BASE rules."""
    from mace.codes.crystal.d3 import d3_kpoints
    from d12_parsers import CrystalOutputParser
    disagree, changed, rules = [], Counter(), Counter()
    for p in files:
        text = Path(p).read_text(errors="replace")
        lines = text.split("\n")
        full = dim.from_text(text)
        v = dim.of_output(p)[0]
        rules[full[1]] += 1
        assert v == full[0], (str(p), v, full)
        parser = CrystalOutputParser(str(p))
        parser._extract_dimensionality(lines)
        got = {
            "parser": parser.data["dimensionality"],
            "kp_dim": d3_kpoints.output_dimensionality(str(p)),
            "is_slab": d3_kpoints.is_slab_output(str(p)),
            "optd3": _optd3_dim(p),
            "slab_test": full[0] == 2,       # d3_interactive's expression after P4-C4
            "final": _final_dim(lines),
        }
        want = {
            "parser": WORDS[v] if v is not None else _second_pass(lines),
            "kp_dim": 3 if v is None else v,
            "is_slab": v == 2,
            "optd3": 3 if v is None else v,
            "slab_test": v == 2,
            "final": v if got["final"] is not None and v is not None else got["final"],
        }
        old = {"parser": _old_parser(lines), "kp_dim": _old_kp_dim(text), "is_slab": _old_is_slab(text),
               "optd3": _old_optd3(text), "slab_test": _old_is_slab(text), "final": got["final"]}
        bz = _bz(p)
        if isinstance(bz, dict):
            got["bz"] = int(bz["dim"])
            want["bz"] = v if v is not None else got["bz"]
            old["bz"] = _old_dim_of(bz["cell"].tolist(), _old_kp_dim(text))
        for k in got:
            if got[k] != want[k]:
                disagree.append((str(p), k, got[k], want[k]))
            if got[k] != old[k]:
                changed[k] += 1
        if v is not None and "SLAB GROUP" in text and v != 2:
            disagree.append((str(p), "SLAB GROUP printed and the reader is not 2", v))
    print("[p4-standalone] %s: %d files, rules %s, changed from $BASE %s"
          % (label, len(files), dict(sorted(rules.items())), dict(sorted(changed.items()))))
    assert not disagree, disagree[:10]
    return {k: changed.get(k, 0) for k in CHANGED[label]}


# -- 1. each reader equals the one reader ----------------------------------------------------------------

def test_readers_agree_on_fixtures():
    assert _sweep("fixtures", [DATA / n for n in FIXTURES]) == CHANGED["fixtures"]


def test_readers_agree_on_suite(suite_outputs):
    assert _sweep("suite", suite_outputs) == CHANGED["suite"]


def test_readers_agree_on_corpus():
    _, files = _corpus_root()
    assert _sweep("corpus", files) == CHANGED["corpus"]


# -- 2. the listed classes --------------------------------------------------------------------------------

def test_helix_banner_reads_as_polymer():
    from listed_p4_standalone import kpoints_dim, parser_dim
    text = " HELIX CALCULATION\n CRYSTAL - SCF - TYPE OF CALCULATION :  RESTRICTED CLOSED SHELL\n"
    # $BASE: the first pass had no HELIX branch; the second pass read "CRYSTAL - SCF" as CRYSTAL
    assert _old_parser(text.split("\n")) == "CRYSTAL"
    assert parser_dim(text) == "POLYMER"
    assert kpoints_dim(text) == 1


def test_pcrystal_properties_output_reads_its_cell():
    from listed_p4_standalone import parser_dim
    text = (DATA / "c1_slabcut_doss.out").read_text(errors="replace")
    assert " INFORMATION **** SET_MPP **** PCRYSTAL CALCULATION" in text
    assert _old_parser(text.split("\n")) == "CRYSTAL"       # "CRYSTAL CALCULATION" inside "PCRYSTAL ..."
    assert parser_dim(text) == "SLAB"


def test_nanotube_is_one_dimensional():
    from mace.codes.crystal.d3 import d3_bz
    from mace.codes.crystal.d3 import d3_kpoints
    out = DATA / "c3_nanotube.out"
    assert d3_kpoints.output_dimensionality(str(out)) == 1
    assert d3_kpoints.is_slab_output(str(out)) is False
    st = _bz(out)
    if st == "no seekpath":
        pytest.skip("seekpath not installed")
    assert st["dim"] == 1
    assert d3_bz._dim_of(st["cell"], 2) == 2          # a reader's answer other than 3 is kept as given


def test_slab_test_in_band_configuration(monkeypatch):
    """d3_interactive reads a slab's corresponding space group only for the reader's 2D: the SLAB
    control yes, the nanotube (1D, printed with its input slab's plane group) no."""
    d3i = pytest.importorskip("mace.codes.crystal.d3.d3_interactive")
    from mace.codes.crystal.d12 import menu_nav
    calls = []
    real = d3i._dimensionality.from_text

    def spy(text):
        calls.append(len(text))
        return real(text)

    monkeypatch.setattr(d3i._dimensionality, "from_text", spy)
    seen = {}
    for name in ("c4_slab.out", "c3_nanotube.out"):
        answers = iter(["1"])
        monkeypatch.setattr(d3i, "_nav_read", lambda *a, **k: next(answers, ""))
        monkeypatch.setattr(menu_nav, "_REAL_INPUT", lambda *a, **k: next(answers, ""))
        monkeypatch.setattr("builtins.input", lambda *a, **k: next(answers, ""))
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            d3i.configure_band_calculation(str(DATA / name))
        seen[name] = [ln for ln in printed.getvalue().splitlines() if ln.startswith("Detected ")]
    assert len(calls) == 2
    assert seen["c4_slab.out"] == ["Detected layer group: 61 (square)"]
    assert seen["c3_nanotube.out"] and "183" not in seen["c3_nanotube.out"][0]


# -- 3. from_lengths, and _from_cell on the same rule -----------------------------------------------------

@pytest.mark.parametrize("lengths, want, cell", [
    ((3.0, 3.0, 500.0), 2, 2),
    ((3.0, 500.0, 500.0), 1, 1),
    ((3.0, 3.0, 3.0), None, 3),
    ((500.0, 500.0, 500.0), 0, 0),
    ((500.0, 3.0, 3.0), None, 3),
    ((3.0, 499.0, 499.0), 1, 1),
    ((3.0, 498.99, 500.0), 2, 2),
])
def test_from_lengths_and_from_cell(lengths, want, cell):
    assert dim.from_lengths(lengths) == want
    text = ("\n LATTICE PARAMETERS  (ANGSTROMS AND DEGREES) - PRIMITIVE CELL\n"
            "         A              B              C           ALPHA      BETA       GAMMA \n"
            "     %.8f     %.8f     %.8f    90.000000  90.000000 120.000000\n" % lengths)
    assert dim._from_cell(text) == cell


def _properties_outputs(files):
    out = []
    for p in files:
        text = Path(p).read_text(errors="replace")
        if dim.PROPERTIES_HEADER in text:
            out.append((p, text))
    return out


def _cell_rule_unchanged(label, files):
    props = _properties_outputs(files)
    moved = [(str(p), _old_from_cell(t), dim._from_cell(t)) for p, t in props if _old_from_cell(t) != dim._from_cell(t)]
    counts = Counter(dim._from_cell(t) for _, t in props)
    print("[p4-standalone] %s: %d properties outputs, _from_cell %s" % (label, len(props), dict(counts)))
    assert not moved, moved[:10]
    for p, t in props:
        assert dim.of_output(p) == dim.from_text(t), str(p)
    return len(props)


def test_cell_rule_unchanged_on_suite(suite_outputs):
    assert _cell_rule_unchanged("suite", suite_outputs) > 0


def test_cell_rule_unchanged_on_corpus():
    _, files = _corpus_root()
    assert _cell_rule_unchanged("corpus", files) > 0


# -- 4. numbers ------------------------------------------------------------------------------------------

def test_fortran_token():
    assert numbers.fortran_token("-3.272223981519-101") == "-3.272223981519E-101"
    assert numbers.fortran_token("2.222358646943-101") == "2.222358646943E-101"
    assert numbers.fortran_token("-1.213352918592-100") == "-1.213352918592E-100"
    assert numbers.fortran_token("1.5+100") == "1.5E+100"
    for same in ("1.381756980005E-68", "0.5", "-5.000000000000E-01", "12", "-8.9595+15", "abc", ""):
        assert numbers.fortran_token(same) == same
    assert numbers.fortran_float("-3.272223981519-101") == -3.272223981519e-101
    assert numbers.fortran_float("-5.000000000000E-01") == -0.5
    with pytest.raises(ValueError):
        numbers.fortran_float("*******")
    with pytest.raises(ValueError):
        float("*******")


# -- 5. ruling 4b on the real line -------------------------------------------------------------------------

# test/SP/Ag2S_mp-2025704_..._sp_B3LYP-D3-D3_optimized.out lines 112, 117, 166-184 and 1188, as printed
AG2S_EXCERPT = (
    " CRYSTAL CALCULATION\n"
    " SPACE GROUP (CENTROSYMMETRIC)        :  P 21/M          \n"
    " GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    3\n"
    " (NON PERIODIC DIRECTION: LATTICE PARAMETER FORMALLY SET TO 500)\n"
    " *******************************************************************************\n"
    " LATTICE PARAMETERS (ANGSTROMS AND DEGREES) - BOHR = 0.5291772083 ANGSTROM\n"
    " PRIMITIVE CELL - CENTRING CODE 1/0 VOLUME=   122.433232 - DENSITY  6.667 g/cm^3\n"
    "         A              B              C           ALPHA      BETA       GAMMA \n"
    "     3.71067678     5.74413120     5.74409928    90.000000  89.961237  90.000000\n"
    " *******************************************************************************\n"
    " ATOMS IN THE ASYMMETRIC UNIT    3 - ATOMS IN THE UNIT CELL:    6\n"
    "     ATOM                 X/A                 Y/B                 Z/C    \n"
    " *******************************************************************************\n"
    "      1 T 247 AG   -3.272223981519-101  1.381756980005E-68  2.222358646943-101\n"
    "      2 F 247 AG    3.272223981519-101 -5.000000000000E-01 -2.222358646943-101\n"
    "      3 T 247 AG   -1.733226255785E-19 -2.936526484456E-33 -5.000000000000E-01\n"
    "      4 F 247 AG    4.351780891862E-20  5.000000000000E-01 -5.000000000000E-01\n"
    "      5 T  16 S     3.540580341272E-01 -2.500000000000E-01 -2.501122952231E-01\n"
    "      6 F  16 S    -3.540580341272E-01  2.500000000000E-01  2.501122952231E-01\n"
    "\n"
    " T = ATOM BELONGING TO THE ASYMMETRIC UNIT\n"
    " TTTTTTTTTTTTTTTTTTTTTTTTTTTTTT END         TELAPSE      196.54 TCPU      194.18\n"
)


def test_fortran_exponent_recovery_and_cif():
    from listed_p4_standalone import cif_geometry_valid, recovery_atoms
    assert recovery_atoms(AG2S_EXCERPT) == [[247, -3.272223981519e-101, 1.381756980005e-68, 2.222358646943e-101],
                                            [247, -1.733226255785e-19, -2.936526484456e-33, -0.5],
                                            [16, 0.3540580341272, -0.25, -0.2501122952231]]
    assert cif_geometry_valid(AG2S_EXCERPT) == [True, ""]


def test_fortran_exponent_parser_stores_e_form(tmp_path):
    from d12_parsers import CrystalOutputParser
    out = tmp_path / "ag2s.out"
    out.write_text(AG2S_EXCERPT)
    data = _quiet(CrystalOutputParser(str(out)).parse)
    assert [(c["x"], c["y"], c["z"]) for c in data["coordinates"][:2]] == [
        ("-3.272223981519E-101", "1.381756980005E-68", "2.222358646943E-101"),
        ("3.272223981519E-101", "-5.000000000000E-01", "-2.222358646943E-101")]
    # every other token stays as printed
    assert data["coordinates"][4]["x"] == "3.540580341272E-01"


def test_fortran_exponent_cif_matches_gui_on_corpus():
    """On the real file the CIF converter reads all six atoms; each atom the GUI reader gives has the
    CIF atom of the same species within 1e-6 A. (The GUI reader and d3_bz/seekpath_interface skip the
    two atoms printed with the Fortran exponent and give four: a known product bug, owner pending,
    outside this WP's files.)"""
    pytest.importorskip("ase")
    corpus, _ = _corpus_root()
    from corpus_golden import item_13
    path = corpus / AG2S
    cif = item_13.guarded(item_13.read_cif, path)
    gui = item_13.guarded(item_13.read_gui, path)
    rec = item_13.guarded(item_13.read_recovery, path)
    assert cif["status"] == "ok" and cif["extra"]["valid"], cif["message"]
    assert cif["n_atoms"] == 6
    assert rec["header"]["status"] == "ok"
    assert gui["status"] == "ok"
    assert item_13.lattice_diff(cif, gui) < 1e-6
    for species, q in zip(gui["species"], gui["positions"]):
        best = min(math.dist(p, q) for s, p in zip(cif["species"], cif["positions"]) if s == species)
        assert best < 1e-6, (species, q, best)


# -- 6. loading ---------------------------------------------------------------------------------------------

def _launch(code, *args, cwd):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM")}
    return subprocess.run([sys.executable, "-I", "-c", code, *map(str, args)], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=120)


def _run(code, *args, cwd, extra_path=None):
    r = _launch(code, *args, cwd=cwd)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


# decision 24: the by-path branch is gone. A library module imports mace plainly and does not bootstrap.
# 2026-11-04, P3M-A (orchestrator ruling S3, the PS rule, decisions 23/24): since the move d3_kpoints in
# Crystal_d3/ is a library stand-in of mace.codes.crystal.d3.d3_kpoints, so it no longer reaches mace through
# seekpath_interface's `import _mace_path` either: with only the old folder on sys.path both stop at `mace`
def test_without_mace_on_the_path(tmp_path):
    for module in ("d3_bz", "d3_kpoints"):
        alone = _launch("import sys\nsys.path.insert(0, sys.argv[1])\nimport %s\n" % module, REPO_ROOT / "Crystal_d3",
                        cwd=tmp_path)
        assert alone.returncode == 1 and "ModuleNotFoundError: No module named 'mace'" in alone.stderr, (
            module, alone.stderr)


def test_import_branch_with_the_repo(tmp_path):
    code = ("import json, sys, time\n"
            "sys.path[:0] = [sys.argv[1], sys.argv[1] + '/Crystal_d12', sys.argv[1] + '/Crystal_d3']\n"
            "t0 = time.time()\n"
            "import d3_kpoints, d3_bz, d3_interactive, CRYSTALOptToD3, d12_parsers\n"
            "dt = time.time() - t0\n"
            "m = sys.modules['mace.codes.crystal.dimensionality']\n"
            "mods = (d3_kpoints, d3_bz, d3_interactive, CRYSTALOptToD3, d12_parsers)\n"
            "print(json.dumps({'same': all(x._dimensionality is m for x in mods),\n"
            "                  'numbers': d12_parsers._numbers is sys.modules['mace.codes.crystal.numbers'],\n"
            "                  'dim': d3_kpoints.output_dimensionality(sys.argv[2]), 'seconds': dt}))\n")
    got = _run(code, REPO_ROOT, DATA / "c1_slabcut.out", cwd=tmp_path)
    print("[p4-standalone] import branch: %s" % json.dumps(got))
    assert got == dict(got, same=True, numbers=True, dim=2)


def test_flat_copy(tmp_path):
    from mace.utils.copy_dependencies import copy_dependencies
    flat = tmp_path / "flat"
    flat.mkdir()
    _quiet(copy_dependencies, str(flat))
    for name in ("d12_parsers", "CRYSTALOptToD3", "d3_interactive", "d3_bz", "d3_kpoints"):
        assert (flat / (name + ".py")).is_file(), name
    code = ("import json, sys\n"
            "sys.path[:0] = [sys.argv[1]] + sys.argv[3:]\n"
            "try:\n"
            "    import d3_kpoints, d3_bz, d3_interactive, CRYSTALOptToD3, d12_parsers\n"
            "except Exception as exc:\n"
            "    print(json.dumps({'raised': type(exc).__name__})); raise SystemExit(0)\n"
            "m = sys.modules.get('mace.codes.crystal.dimensionality')\n"
            "mods = (d3_kpoints, d3_bz, d3_interactive, CRYSTALOptToD3, d12_parsers)\n"
            "print(json.dumps({'same': m is not None and all(x._dimensionality is m for x in mods),\n"
            "                  'dim': d3_kpoints.output_dimensionality(sys.argv[2])}))\n")
    with_repo = _run(code, flat, DATA / "c1_slabcut.out", REPO_ROOT, cwd=tmp_path)
    without = _launch(code, flat, DATA / "c1_slabcut.out", cwd=tmp_path)
    print("[p4-standalone] flat copy: with the repo %s, without rc=%d %r" % (with_repo, without.returncode,
                                                                              without.stderr))
    assert with_repo == {"same": True, "dim": 2}
    # decision 24: no copy of the reader; a flat copy needs `mace`. 2026-11-04, P3M-A (orchestrator ruling S3, the
    # PS rule): the flat d3_kpoints.py is a library stand-in that imports the package without the bootstrap, so
    # without mace or MACE_HOME the first import raises ModuleNotFoundError (caught and printed by the probe)
    assert (without.returncode, json.loads(without.stdout.strip().splitlines()[-1])) == (
        0, {"raised": "ModuleNotFoundError"}), without.stderr


# `COLUMNS=80 python <script> --help` at $BASE (c2060029), the same bytes under CPython 3.11 and 3.12;
# CRYSTALOptToD3 re-recorded by V1-P456 (class HB-D3: added calc types and options only); CrystalOutToCif and
# CRYSTALOptToD3 re-recorded for UXR2-y (an example per calculation type, --calc-type TYPE, no blank last line)
# help form ("Usage:", short placeholders, sentence-case group titles, wrapping at 79): re-pinned, the parser unchanged
HELP_SHA256 = {
    "Crystal_d3/CRYSTALOptToD3.py": "9c70141fe035b7e7b8da73bf0d652861f2e0ca371a7acf769f8742ad0ebd60a4",
    "Crystal_d12/CrystalOutToCif.py": "b8fbe623c9fac0b1ed7c40f1ffc10681a898dd91eafe498ae5e2f03ff8b108cf",
}


@pytest.mark.parametrize("script", sorted(HELP_SHA256))
def test_help_unchanged(script, tmp_path):
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        pytest.skip("argparse's help layout was measured on 3.11 and 3.12")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env["COLUMNS"] = "80"
    r = subprocess.run([sys.executable, str(REPO_ROOT / script), "--help"], cwd=str(tmp_path), env=env,
                       capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert hashlib.sha256(r.stdout).hexdigest() == HELP_SHA256[script], r.stdout.decode(errors="replace")
