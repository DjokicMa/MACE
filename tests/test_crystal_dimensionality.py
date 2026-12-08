"""The one CRYSTAL-text dimensionality reader (`mace/codes/crystal/dimensionality.py`, decisions 23, 24).

Truth: the seven P4-C0 outputs of edited geometries (CRYSTAL23 on MSU HPCC, `tests/data/crystal_dimensionality`,
`SOURCES.json` holds each run's deck, edit and true dimensionality). Head read equals full read, and the
reader equals `CrystalPropertyExtractor._dimensionality` wherever that answers, on the fixtures, every
output of examples/suite and (when present) every output of test/. The module imports nothing from
`mace`, so the frozen scripts can load it by file path; reading through `CrystalBackend` builds no
capability record (no `get()`, CODES §6 REV-W7 gate).
"""
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from mace.codes.crystal import dimensionality as dim

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DATA = HERE / "data" / "crystal_dimensionality"
SOURCES = json.loads((DATA / "SOURCES.json").read_text())
FIXTURES = sorted(k for k in SOURCES if not k.startswith("_"))
CORPUS_FLOOR = 700


@pytest.fixture(autouse=True)
def _fresh_cache():
    dim.clear_cache()
    yield
    dim.clear_cache()


def _corpus_outputs():
    from helpers import CORPUS
    files = sorted(CORPUS.glob("*/*.out")) if CORPUS.is_dir() else []
    if not files:
        pytest.skip("test/ corpus not present")
    assert len(files) >= CORPUS_FLOOR, "only %d corpus outputs: is test/ mounted?" % len(files)
    return files


@pytest.fixture(scope="module")
def suite_outputs(tmp_path_factory):
    from mace.examples_suite import copy_suite
    dest = tmp_path_factory.mktemp("suite") / "s"
    copy_suite(dest, hydrated=True)
    files = sorted(dest.rglob("*.out"))
    assert files
    return files


# -- 1. truth on the P4-C0 fixtures -------------------------------------------------------------------

def test_fixtures_and_sources_agree():
    assert len(FIXTURES) == 7
    for name in FIXTURES:
        p = DATA / name
        assert p.is_file(), name
        assert p.stat().st_size == SOURCES[name]["bytes"], name
        assert not p.with_suffix(".d12").exists() and not p.with_suffix(".d3").exists(), name


@pytest.mark.parametrize("name", FIXTURES)
def test_of_output_reads_the_truth(name):
    src = SOURCES[name]
    assert dim.of_output(DATA / name) == (src["true_dimensionality"], src["rule"])


@pytest.mark.parametrize("name", FIXTURES)
def test_dimensionality_of_reads_the_truth(name):
    from mace.codes.crystal.backend import CrystalBackend
    assert CrystalBackend().dimensionality_of(DATA / name) == SOURCES[name]["true_dimensionality"]


# -- 2. each rule on synthetic text -------------------------------------------------------------------

def _cell(a, b, c):
    return ("\n LATTICE PARAMETERS  (ANGSTROMS AND DEGREES) - PRIMITIVE CELL\n"
            "         A              B              C           ALPHA      BETA       GAMMA \n"
            "     %.8f     %.8f     %.8f    90.000000  90.000000 120.000000\n" % (a, b, c))


PROPS = "\n                         CRYSTAL - PROPERTIES\n"


@pytest.mark.parametrize("text, want", [
    (" CRYSTAL CALCULATION\n GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    2\n", (2, "line")),
    (PROPS + _cell(2.98, 2.98, 500.0), (2, "cell")),
    (PROPS + _cell(2.98, 500.0, 500.0), (1, "cell")),
    (PROPS + _cell(2.98, 2.98, 2.98), (3, "cell")),
    (" INFORMATION **** SET_MPP **** PCRYSTAL CALCULATION\n", (None, "none")),
    (" HELIX CALCULATION\n", (1, "banner")),
    (" MOLECULAR CALCULATION\n", (0, "banner")),
    (" SLAB CALCULATION\n", (2, "banner")),
    (" POLYMER CALCULATION\n", (1, "banner")),
    (" CRYSTAL CALCULATION\n", (3, "banner")),
    (" * CLUSTER CALCULATION\n", (None, "none")),
    ("* CLUSTER CALCULATION\n", (None, "none")),
    ("  CRYSTAL CALCULATION\n", (None, "none")),
    (" DIMENSIONALITY OF THE SYSTEM    7\n", (None, "none")),
    (" DIMENSIONALITY OF THE SYSTEM    7\n DIMENSIONALITY OF THE SYSTEM    1\n", (1, "line")),
    (" DIMENSIONALITY OF THE SYSTEM    7\n SLAB CALCULATION\n", (2, "banner")),
    (" SLAB CALCULATION\n" + _cell(2.98, 2.98, 2.98), (3, "cell")),
    ("", (None, "none")),
])
def test_rules_on_synthetic_text(text, want):
    assert dim.from_text(text) == want


# One case per "not established" item (P4_C0_EDITED_GEOMETRY.md); each asserts what the rule gives today.

def test_gap_properties_output_of_a_1d_edited_run():
    # the properties-cell rule for 1D (b = c = 500) was never seen on a real NANOTUBE properties run
    assert dim.from_text(PROPS + _cell(4.2, 500.0, 500.0)) == (1, "cell")


def test_gap_properties_output_of_a_0d_edited_run():
    # what a 0D properties run prints is unknown: with no cell the reader has no evidence (callers pass the
    # parent's carried value); a cell printed as a = b = c = 500 reads as 0D (P4-C4: `_from_cell` and
    # `from_lengths` share one rule; before, the extractor's b = c = 500 test read it as 1D; REV-W9 nit 11)
    assert dim.from_text(PROPS) == (None, "none")
    assert dim.from_text(PROPS + _cell(500.0, 500.0, 500.0)) == (0, "cell")


def test_gap_cluster_from_a_2d_input():
    # the banner names the input geometry (2D); CRYSTAL's DIMENSIONALITY line names the cluster
    text = " SLAB CALCULATION\n * CLUSTER CALCULATION\n GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    0\n"
    assert dim.from_text(text) == (0, "line")
    assert dim.from_text(" SLAB CALCULATION\n * CLUSTER CALCULATION\n") == (2, "banner")


def test_gap_molecule_and_nanotube_edits():
    # MOLECULE extraction from a molecular crystal, and SWCNT (NANOMULTI, NANORODS, FULLE, WULFF alike)
    assert dim.from_text(" CRYSTAL CALCULATION\n GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    0\n"
                         ) == (0, "line")
    assert dim.from_text(" SLAB CALCULATION\n GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    1\n"
                         ) == (1, "line")


def test_gap_restart_after_an_edit(tmp_path):
    # a restart (EXTERNAL/GUESSP) whose evidence is printed late: the full read finds it past the head
    filler = (" " + "x" * 70 + "\n") * (dim.HEAD_BYTES // 72 + 50)
    text = filler + " GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    2\n"
    p = tmp_path / "restart.out"
    p.write_text(text)
    assert p.stat().st_size > dim.HEAD_BYTES
    assert dim.of_output(p) == dim.from_text(text) == (2, "line")
    late_banner = tmp_path / "late_banner.out"
    late_banner.write_text(filler + " POLYMER CALCULATION\n")
    assert dim.of_output(late_banner) == (1, "banner")


def test_gap_newciftod12_slabcut_deck():
    # a SLABCUT deck written by NewCifToD12: CRYSTAL prints the same text as for the hand deck of case 1
    text = (DATA / "c1_slabcut.out").read_text(errors="replace")
    assert " CRYSTAL CALCULATION" in text
    assert dim.from_text(text) == (2, "line")


# The head-read guards (REV-W9 minor 6): the cut at the last newline, the properties-header guard, and a
# head hit reading at most HEAD_BYTES; the header shortcut is the module docstring's named deviation.

def _cell_text_split_at_head(c_text):
    """A properties output whose primitive-cell row is cut by HEAD_BYTES inside its third number."""
    header = PROPS + ("\n LATTICE PARAMETERS  (ANGSTROMS AND DEGREES) - PRIMITIVE CELL\n"
                      "         A              B              C           ALPHA      BETA       GAMMA \n")
    row = "     2.98000000     2.98000000     %s    90.000000  90.000000 120.000000\n" % c_text
    split_at = row.index(c_text) + 1                    # the head ends after the first digit of c
    pad = dim.HEAD_BYTES - len(header) - split_at
    filler = (" " + "y" * 70 + "\n") * (pad // 72)
    filler += " " * (pad - len(filler) - 1) + "\n"
    text = filler + header + row + " END\n"
    assert len((filler + header).encode()) + split_at == dim.HEAD_BYTES
    return text


def test_head_cut_keeps_a_split_cell_row_whole(tmp_path):
    text = _cell_text_split_at_head("500.00000000")
    p = tmp_path / "split.out"
    p.write_text(text)
    assert p.stat().st_size > dim.HEAD_BYTES
    # without the cut the head would read c = 5 (3D)
    assert dim.of_output(p) == dim.from_text(text) == (2, "cell")


def test_cell_without_properties_header_waits_for_the_line(tmp_path):
    cell = ("\n LATTICE PARAMETERS  (ANGSTROMS AND DEGREES) - PRIMITIVE CELL\n"
            "         A              B              C           ALPHA      BETA       GAMMA \n"
            "     2.98000000     2.98000000     2.98000000    90.000000  90.000000 120.000000\n")
    filler = (" " + "x" * 70 + "\n") * (dim.HEAD_BYTES // 72 + 50)
    text = cell + filler + " GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    2\n"
    p = tmp_path / "late_line.out"
    p.write_text(text)
    # no properties header in the head: the head's cell is not taken, the full read finds the line
    assert dim.of_output(p) == dim.from_text(text) == (2, "line")


class _CountingFile:
    def __init__(self, fh, reads):
        self._fh, self._reads = fh, reads

    def read(self, *args):
        data = self._fh.read(*args)
        self._reads.append(len(data))
        return data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._fh.close()

    def __getattr__(self, name):
        return getattr(self._fh, name)


def test_head_hit_reads_at_most_head_bytes(tmp_path, monkeypatch):
    reads = []
    real_open = open
    monkeypatch.setattr(dim, "open", lambda *a, **k: _CountingFile(real_open(*a, **k), reads), raising=False)
    # the line sits past 1 KiB but inside the head; the file is four heads long
    filler = (" " + "z" * 70 + "\n") * 400
    text = filler + " GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    1\n" + filler * 10
    p = tmp_path / "big.out"
    p.write_text(text)
    assert p.stat().st_size > 4 * dim.HEAD_BYTES
    assert dim.of_output(p) == (1, "line")
    assert sum(reads) <= dim.HEAD_BYTES == 64 * 1024, reads
    # a properties header with its cell in the head stops there too
    reads.clear()
    p2 = tmp_path / "props.out"
    p2.write_text(PROPS + _cell(2.98, 2.98, 500.0) + filler * 10)
    assert dim.of_output(p2) == (2, "cell")
    assert sum(reads) <= dim.HEAD_BYTES, reads


def test_header_shortcut_is_the_named_deviation(tmp_path):
    # a properties header and cell in the head, a DIMENSIONALITY line past HEAD_BYTES: the head answers
    # "cell", the whole text "line" (no CRYSTAL output prints both; module docstring, named deviation)
    filler = (" " + "w" * 70 + "\n") * (dim.HEAD_BYTES // 72 + 50)
    text = PROPS + _cell(2.98, 500.0, 500.0) + filler + " DIMENSIONALITY OF THE SYSTEM    3\n"
    p = tmp_path / "both.out"
    p.write_text(text)
    assert dim.of_output(p) == (1, "cell")
    assert dim.from_text(text) == (3, "line")


# -- 3, 4. head read equals full read; equal to the extractor where it answers ------------------------

def _sweep(label, files):
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    differ, extractor_differ, rules, only_reader = [], [], Counter(), 0
    for p in files:
        text = Path(p).read_text(errors="replace")
        full = dim.from_text(text)
        head = dim.of_output(p)
        rules[full[1]] += 1
        if head != full:
            differ.append((str(p), head, full))
        ext = CrystalPropertyExtractor._dimensionality(text)
        if ext is not None and ext != full[0]:
            extractor_differ.append((str(p), ext, full))
        if ext is None and full[0] is not None:
            only_reader += 1
    print("[crystal-dimensionality] %s: %d files, rules %s, extractor None and reader answers: %d"
          % (label, len(files), dict(sorted(rules.items())), only_reader))
    assert not differ, differ[:10]
    assert not extractor_differ, extractor_differ[:10]
    return only_reader


def test_head_equals_full_and_extractor_on_fixtures():
    _sweep("fixtures", [DATA / n for n in FIXTURES])


def test_head_equals_full_and_extractor_on_suite(suite_outputs):
    _sweep("suite", suite_outputs)


def test_head_equals_full_and_extractor_on_corpus():
    files = _corpus_outputs()
    t0 = time.time()
    only_reader = _sweep("corpus", files)
    print("[crystal-dimensionality] corpus sweep %.1f s" % (time.time() - t0))
    assert only_reader == 0


# -- 5. the cache ---------------------------------------------------------------------------------------

def test_cache_does_not_reopen_an_unchanged_file(tmp_path, monkeypatch):
    p = tmp_path / "a.out"
    p.write_text(" GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    2\n")
    opened = []
    real_open = open

    def counting_open(*args, **kwargs):
        opened.append(args[0])
        return real_open(*args, **kwargs)

    monkeypatch.setattr(dim, "open", counting_open, raising=False)
    assert dim.of_output(p) == (2, "line")
    assert dim.of_output(p) == (2, "line")
    assert len(opened) == 1
    # a new size: the answer follows the content
    p.write_text(" GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    1\n extra\n")
    assert dim.of_output(p) == (1, "line")
    assert len(opened) == 2
    # the same size, a new mtime_ns
    st = p.stat()
    p.write_text(" GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    0\n extra\n")
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert p.stat().st_size == st.st_size
    assert dim.of_output(p) == (0, "line")
    assert len(opened) == 3
    dim.clear_cache()
    assert len(dim._CACHE) == 0
    assert dim.of_output(p) == (0, "line")
    assert len(opened) == 4


def test_cache_is_bounded(tmp_path):
    for i in range(300):
        p = tmp_path / ("f%03d.out" % i)
        p.write_text(" CRYSTAL CALCULATION\n")
        assert dim.of_output(p) == (3, "banner")
    assert len(dim._CACHE) <= 256


def test_missing_path_and_directory_read_nothing(tmp_path):
    assert dim.of_output(tmp_path / "missing.out") == (None, "none")
    assert dim.of_output(tmp_path) == (None, "none")
    assert dim.of_output(str(tmp_path / "missing.out")) == (None, "none")
    assert len(dim._CACHE) == 0


def test_cache_under_threads(tmp_path):
    files = []
    for i in range(600):
        p = tmp_path / ("t%03d.out" % i)
        p.write_text(" GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    %d\n" % (i % 4))
        files.append((p, i % 4))
    wrong = []
    start_line = threading.Barrier(8)

    def work(k):
        start = k * 75
        order = files[start:] + files[:start]
        if k % 2:
            order.reverse()
        start_line.wait()
        for p, want in order:
            got = dim.of_output(p)
            if got != (want, "line"):
                wrong.append((str(p), got))
        return len(order)

    # .result() raises in this thread whatever a worker raised
    with ThreadPoolExecutor(max_workers=8) as pool:
        done = [f.result() for f in [pool.submit(work, k) for k in range(8)]]
    assert done == [600] * 8
    assert not wrong, wrong[:5]
    assert len(dim._CACHE) <= 256


# -- 6. dimensionality_of and the carried value -------------------------------------------------------

def test_dimensionality_of_carried_value_wins(monkeypatch):
    from mace.codes.crystal.backend import CrystalBackend
    calls = []
    real = dim.of_output

    def spy(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(dim, "of_output", spy)
    b = CrystalBackend()
    p = DATA / "c1_slabcut.out"
    assert b.dimensionality_of(p, carried=3) == 3
    assert calls == []
    assert b.dimensionality_of(p, carried=None) == 2
    assert len(calls) == 1
    with pytest.raises(ValueError):
        b.dimensionality_of(p, carried=5)
    assert len(calls) == 1
    assert b.dimensionality_of(DATA / "missing.out") is None


# -- 7. by-path load without mace (CARRY 5) -----------------------------------------------------------

def test_by_path_load_without_mace(tmp_path):
    code = (
        "import importlib.util, json, sys\n"
        "def load(name, path):\n"
        "    spec = importlib.util.spec_from_file_location(name, path)\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod)\n"
        "    return mod\n"
        "d = load('_mace_crystal_dimensionality', sys.argv[1])\n"
        "s = load('_mace_crystal_shrink', sys.argv[2])\n"
        "rec = s.shrink_record('t\\nCRYSTAL\\nSHRINK\\n0 8\\n4 4 1\\nEND\\n')\n"
        "print(json.dumps({'dim': d.of_output(sys.argv[3]), 'rec': rec, 'factors': s.mesh_factors(rec),\n"
        "                  'mace': 'mace' in sys.modules}))\n")
    crystal = REPO_ROOT / "mace" / "codes" / "crystal"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-I", "-c", code, str(crystal / "dimensionality.py"),
                        str(crystal / "shrink.py"), str(DATA / "c1_slabcut.out")],
                       cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    print("[crystal-dimensionality] by-path load: %s" % json.dumps(got))
    assert got == {"dim": [2, "line"], "rec": [["0", "8"], ["4", "4", "1"]],
                   "factors": [[4, 4, 1], 8], "mace": False}


# -- 8. no capability record on this path (CARRY 4) ---------------------------------------------------

def test_dimensionality_of_builds_no_capability_record():
    from helpers import minimal_env
    code = ("import json, sys, time\n"
            "t0 = time.time()\n"
            "from mace.codes.crystal.backend import CrystalBackend\n"
            "v = CrystalBackend().dimensionality_of(sys.argv[1])\n"
            "dt = time.time() - t0\n"
            "print(json.dumps({'value': v, 'seconds': dt,\n"
            "                  'loaded': [m for m in ('CRYSTALOptToD3', 'seekpath', 'mace.gui.setup')\n"
            "                             if m in sys.modules]}))\n")
    r = subprocess.run([sys.executable, "-c", code, str(DATA / "c1_slabcut.out")], cwd=str(REPO_ROOT),
                       env=minimal_env(PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    print("[crystal-dimensionality] CrystalBackend().dimensionality_of in a fresh process: %.3f s, loaded %s"
          % (got["seconds"], got["loaded"]))
    assert got["value"] == 2
    assert got["loaded"] == []


# -- 9. every remaining reader agrees (CARRY 2; P4-C4 owns this part) -------------------------------------
# Each reader that remains after W10, called as its caller calls it, equals CrystalBackend().dimensionality_of
# (the one reader, no carried value) read through its form and its documented default for "no answer".
# The parametrize id names the work package that routes the reader: on one WP's branch only its own ids can
# pass; INT-W10 runs the whole part after P4-C1a, P4-C2, P4-C3 and P4-C5 are merged (P4-C4 last).

_WORDS = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}
_SKIP = object()            # the reader has no answer here (its own "no answer"), or the form says nothing


def _quiet(fn, *args, **kwargs):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args, **kwargs)


def _r_parser(path, text):
    from mace.codes.crystal.d12.d12_parsers import CrystalOutputParser
    p = CrystalOutputParser(str(path))
    p._extract_dimensionality(text.split("\n"))
    return p.data["dimensionality"]


def _r_final(path, text):
    from mace.codes.crystal.d3 import d3_kpoints as K
    lines = text.split("\n")
    if K._geometry_blocks is None:
        pytest.skip("seekpath_interface unavailable")
    block, _ = K.select_geometry_block(K._geometry_blocks(lines), lines)
    return _SKIP if block is None else K._final_dimensionality(lines, block["line"])


def _r_bz(path, text):
    pytest.importorskip("seekpath")
    from mace.codes.crystal.d3 import d3_bz
    st = _quiet(d3_bz.structure_of, str(path))
    return _SKIP if st is None else int(st["dim"])


def _r_optd3(path, text):
    import types
    from mace.codes.crystal.d3.CRYSTALOptToD3 import D3Generator
    return _quiet(D3Generator._parse_output_file,
                  types.SimpleNamespace(input_file=Path(path), base_name="x"))["dimensionality"]


def _r_read_out_size(path, text):
    from mace.submission.resources_suggest import read_out_size
    info = read_out_size(path)
    return _SKIP if info is None else info.dim


def _r_defects(path, text):
    from mace.defects.structure import parse_geometry
    geom = parse_geometry(text)
    return _SKIP if geom is None else geom.dimensionality


def _r_runinfo(path, text):
    from mace.gui.runinfo import meta_job
    return _quiet(meta_job, path=str(path)).get("dimensionality")


def _r_kpath(path, text):
    from mace.gui.setup import _kpath_dimensionality
    return _kpath_dimensionality(path)


def _imp(module, name, arg):
    def run(path, text):
        import importlib
        fn = importlib.import_module(module)
        for part in name.split("."):
            fn = getattr(fn, part)
        return fn({"path": str(path), "text": text, "lines": text.splitlines()}[arg])
    return run


def _want_int(default):
    """An int; the reader's documented default when the one reader has no answer (_SKIP: not compared)."""
    return lambda ref: default if ref is None else ref


def _want_word(default):
    return lambda ref: default if ref is None else _WORDS[ref]


def _want_is(n):
    return lambda ref: ref == n


# (WP, reader, call(path, text), want(ref))
AGREE = [
    ("P4-C4", "d12_parsers.CrystalOutputParser._extract_dimensionality", _r_parser, _want_word(_SKIP)),
    ("P4-C4", "d3_kpoints.output_dimensionality", _imp("d3_kpoints", "output_dimensionality", "path"), _want_int(3)),
    ("P4-C4", "d3_kpoints.is_slab_output", _imp("d3_kpoints", "is_slab_output", "path"), _want_is(2)),
    ("P4-C4", "d3_kpoints._final_dimensionality", _r_final, _want_int(_SKIP)),
    ("P4-C4", "d3_bz.structure_of", _r_bz, _want_int(_SKIP)),
    ("P4-C4", "CRYSTALOptToD3.D3Generator._parse_output_file", _r_optd3, _want_int(3)),
    ("P4-C2", "phonopy_bridge.parent.output_dimensionality",
     _imp("mace.phonopy_bridge.parent", "output_dimensionality", "text"), _want_int(None)),
    ("P4-C2", "formula_extractor.output_dimensionality",
     _imp("mace.codes.crystal.formula_extractor", "output_dimensionality", "path"), _want_word(None)),
    ("P4-C2", "imaginary_modes.is_molecule", _imp("mace.utils.imaginary_modes", "is_molecule", "text"), _want_is(0)),
    ("P4-C2", "elastic.analysis.dimensionality", _imp("mace.elastic.analysis", "dimensionality", "text"),
     _want_int(None)),
    ("P4-C2", "kchoice.dimensionality_of", _imp("mace.orbitals.kchoice", "dimensionality_of", "text"),
     _want_int(_SKIP)),
    ("P4-C2", "resources_suggest.read_out_size", _r_read_out_size, _want_word("CRYSTAL")),
    ("P4-C2", "defects.structure.parse_geometry", _r_defects, _want_int(3)),
    ("P4-C2", "gui.batch.is_molecule", _imp("mace.gui.batch", "is_molecule", "path"), _want_is(0)),
    ("P4-C5", "gui.runinfo", _r_runinfo, _want_word(None)),
    ("P4-C1a", "gui.structures._out_dimensionality", _imp("mace.gui.structures", "_out_dimensionality", "lines"),
     _want_int(3)),
    ("P4-C1a", "gui.filekind.dim_of_head", _imp("mace.gui.filekind", "dim_of_head", "lines"), _want_int(3)),
    ("P4-C3", "CrystalPropertyExtractor._dimensionality",
     _imp("mace.codes.crystal.properties.extractor", "CrystalPropertyExtractor._dimensionality", "text"),
     _want_int(None)),
    ("P4-C3", "gui.setup._kpath_dimensionality", _r_kpath, _want_int(3)),
]


def _agree_files(suite_outputs):
    from helpers import CORPUS
    files = [("fixtures", DATA / n) for n in FIXTURES] + [("suite", p) for p in suite_outputs]
    corpus = sorted(CORPUS.glob("*/*.out")) if CORPUS.is_dir() else []
    if corpus:
        assert len(corpus) >= CORPUS_FLOOR, "only %d corpus outputs: is test/ mounted?" % len(corpus)
    return files + [("corpus", p) for p in corpus]


@pytest.mark.parametrize("wp, reader, call, want", AGREE, ids=["%s-%s" % (a[0], a[1]) for a in AGREE])
def test_agree(wp, reader, call, want, suite_outputs):
    from mace.codes.crystal.backend import CrystalBackend
    backend = CrystalBackend()
    disagree, compared, skipped = [], Counter(), Counter()
    for label, p in _agree_files(suite_outputs):
        ref = backend.dimensionality_of(p)
        expected = want(ref)
        text = Path(p).read_text(errors="replace")
        try:
            got = call(p, text)
        except Exception as exc:        # a reader that raises disagrees; the message says which file
            got = "raised %s: %s" % (type(exc).__name__, exc)
        if got is _SKIP or expected is _SKIP:
            skipped[label] += 1
            continue
        compared[label] += 1
        if got != expected:
            disagree.append((label, str(p), got, expected))
    print("[crystal-dimensionality] agree[%s-%s]: compared %s, no answer %s, disagree %d"
          % (wp, reader, dict(compared), dict(skipped), len(disagree)))
    assert compared, "no file compared"
    assert not disagree, "%d files disagree: %s" % (len(disagree), disagree[:5])
