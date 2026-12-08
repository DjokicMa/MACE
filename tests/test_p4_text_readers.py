"""P4-C2: the CRYSTAL-text dimensionality readers and the SHRINK readers in mace/ read through the one
dimensionality reader (mace/codes/crystal/dimensionality.py) and the one SHRINK parser
(mace/codes/crystal/shrink.py).

Part 1: each routed dimensionality reader answers as ``from_text``/``of_output`` (its own default when the
reader has none, its own word map) on P4-C0's fixtures, every suite output and every corpus output.
Part 2: each routed SHRINK reader agrees with ``shrink_record``/``mesh_factors`` on every deck; a ``0 ISP``
record reads as the factors CRYSTAL printed in the output beside it; the hand-written decks are pinned.
Part 3: the output patterns moved to shrink.py are the ones kchoice and outfile used.
Part 4: importing ``mace.gui.batch`` or ``mace.orbitals.kchoice`` does not load the reader.

With ``MACE_P4C2_BASE`` naming the JSON step 0 recorded at the W10 base (never committed), parts 1-3 also
compare every reading with the base: every changed SHRINK reading must be a case of the P4-shrink pins.
That JSON was a one-time record of the W10 work, so those three tests skip in every ordinary run.
"""
import io
import json
import lzma
import os
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from helpers import CORPUS, REPO_ROOT, minimal_env
from mace.codes.crystal import shrink
from mace.codes.crystal.dimensionality import from_text, of_output
from mace.core.dimensionality import DIM_LABELS

CORPUS_OUT_FLOOR = 700          # */*.out under test/ (707 at the W10 base)
CORPUS_DECK_FLOOR = 401         # */*.d12 under test/ (401 at the W10 base)
BASE_ENV = "MACE_P4C2_BASE"
LISTED = REPO_ROOT / "tests" / "data" / "listed_changes"
FIXTURES = REPO_ROOT / "tests" / "data" / "crystal_dimensionality"


def _base():
    path = os.environ.get(BASE_ENV)
    if not path:
        pytest.skip(f"{BASE_ENV} is not set (step 0's base readings)")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rel(p):
    # not resolve(): a symlinked test/ would point out of the repository
    return str(Path(p).relative_to(REPO_ROOT))


# -- part 1: the dimensionality readers -------------------------------------------------------------------

def _suite_outputs(tmp):
    files = []
    for top in ("tests", "examples"):
        files += [(_rel(p), p) for p in sorted((REPO_ROOT / top).rglob("*.out"))]
        for xz in sorted((REPO_ROOT / top).rglob("*.out.xz")):
            plain = tmp / (xz.parent.name + "__" + xz.name[:-3])
            plain.write_bytes(lzma.decompress(xz.read_bytes()))
            files.append((_rel(xz), plain))
    return files


def _corpus_outputs():
    if not CORPUS.is_dir():
        pytest.skip("test/ corpus not present")
    files = sorted(CORPUS.glob("*/*.out"))
    assert len(files) >= CORPUS_OUT_FLOOR, "only %d corpus outputs: is test/ mounted?" % len(files)
    return [(_rel(p), p) for p in files]


def _dim_readings(path):
    """Every routed reader's answer for one output (None where the reader reports nothing at all)."""
    from mace.codes.crystal.formula_extractor import output_dimensionality as formula_dim
    from mace.defects.structure import parse_geometry
    from mace.elastic.analysis import dimensionality as elastic_dim
    from mace.gui.batch import is_molecule as batch_is_molecule
    from mace.orbitals.kchoice import dimensionality_of
    from mace.phonopy_bridge.parent import output_dimensionality as parent_dim
    from mace.submission.resources_suggest import read_out_size
    from mace.utils.imaginary_modes import is_molecule as imag_is_molecule
    text = path.read_text(errors="replace")
    size = read_out_size(path)
    try:
        geom = parse_geometry(text)
        defects = None if geom is None else geom.dimensionality
    except ValueError as exc:       # a coordinate CRYSTAL printed without its E (-1.2-100), as at the base
        defects = "ERR:" + type(exc).__name__
    return {
        "parent": parent_dim(text),
        "formula": formula_dim(path),
        "imag": imag_is_molecule(text),
        "elastic": elastic_dim(text),
        "kchoice": dimensionality_of(text),
        "rsize": None if size is None else size.dim,
        "defects": defects,
        "batch": batch_is_molecule(path),
    }, text


def _dim_expected(path, text, got):
    n = from_text(text)[0]
    m = of_output(path)[0]
    assert n == m, f"{path}: from_text {n} != of_output {m}"
    want = {
        "parent": n,
        "formula": DIM_LABELS.get(m),
        "imag": n == 0,
        "elastic": n,
        "batch": m == 0,
    }
    if n is not None:               # else the deck-keyword fallback (input text) decides
        want["kchoice"] = n
    if got["rsize"] is not None:
        want["rsize"] = DIM_LABELS.get(m, "CRYSTAL")
    if isinstance(got["defects"], int):
        want["defects"] = 3 if n is None else n
    return want


def _check_dim(files):
    wrong = []
    for rel, path in files:
        got, text = _dim_readings(path)
        for reader, value in _dim_expected(path, text, got).items():
            if got[reader] != value:
                wrong.append(f"{rel} {reader}: {got[reader]!r} != {value!r}")
    return wrong


def test_dimensionality_readers_on_fixtures_and_suite(tmp_path):
    files = _suite_outputs(tmp_path)
    assert len([f for f in files if f[0].startswith("tests/data/crystal_dimensionality/")]) == 7
    assert len(files) >= 130
    wrong = _check_dim(files)
    print("[p4-text] suite outputs: %d, differ: %d" % (len(files), len(wrong)))
    assert not wrong, wrong[:10]


def test_dimensionality_readers_on_corpus():
    files = _corpus_outputs()
    wrong = _check_dim(files)
    print("[p4-text] corpus outputs: %d, differ: %d" % (len(files), len(wrong)))
    assert not wrong, wrong[:10]


_DEFAULTS = {"imag": False, "batch": False, "rsize": "CRYSTAL", "defects": 3}


def test_dimensionality_none_to_value_against_base(tmp_path):
    """Per-reader counts of the base's no-answer (None, or the reader's default) that now read a value; on
    the corpus no reader changes an answer it had."""
    base = _base()["outputs"]
    files = _suite_outputs(tmp_path) + (_corpus_outputs() if CORPUS.is_dir() else [])
    counts, changed = {}, []
    for rel, path in files:
        got, _ = _dim_readings(path)
        b = base[rel]
        for reader, value in got.items():
            if b[reader] == value:
                continue
            filled = b[reader] is None or b[reader] == _DEFAULTS.get(reader, object())
            key = (reader, "corpus" if rel.startswith("test/") else "suite", "None->value" if filled else "changed")
            counts[key] = counts.get(key, 0) + 1
            if not filled:
                changed.append((rel, reader, b[reader], value))
    for key in sorted(counts):
        print("[p4-text] %s %s %s: %d" % (key + (counts[key],)))
    assert all(rel.startswith("tests/data/crystal_dimensionality/") for rel, *_ in changed), changed
    assert not [c for c in changed if c[0].startswith("test/")]


# -- part 2: the SHRINK readers ---------------------------------------------------------------------------

_TITLE = "t\nCRYSTAL\n0 0 0\n225\n5.43\n1\n14 0.0 0.0 0.0\nEND\n99 0\nEND\n"
HAND = {
    "hand_0isp": _TITLE + "SHRINK\n0 8\n4 4 1\nEND\n",
    "hand_12_24": _TITLE + "SHRINK\n12 24\nEND\n",
    "hand_lower": _TITLE + "shrink\n12 24\nEND\n",
    "hand_double": _TITLE + "SHRINK\n12  24\nEND\n",
    "hand_comment": _TITLE + "SHRINK\n12 24 # mesh\nEND\n",
    "hand_last": _TITLE + "SHRINK\n",
}
READERS = ("kchoice", "deck_edit", "rs", "settings", "dummy", "phon")
READER_NAMES = {          # the names the pins' evidence uses
    "kchoice": "mace.orbitals.kchoice._shrink_record",
    "deck_edit": "mace.defects.deck_edit.host_shrink",
    "rs": "mace.submission.resources_suggest._shrink",
    "settings": "mace.codes.crystal.settings_extractor shrink_factor",
    "dummy": "mace.workflow.dummy_file_creator._extract_shrink",
    "phon": "mace.phonopy_bridge.cli._kpoints",
}


def _safe(fn, *args):
    try:
        return json.loads(json.dumps(fn(*args)))
    except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError) as exc:
        return "ERR:" + type(exc).__name__


def _shrink_readings(text):
    from mace.codes.crystal.settings_extractor import _extract_calculation_parameters
    from mace.defects import DefectError
    from mace.defects.deck_edit import classify_host, host_shrink
    from mace.orbitals.kchoice import _shrink_record
    from mace.phonopy_bridge.cli import _kpoints
    from mace.submission.resources_suggest import _shrink
    from mace.workflow.dummy_file_creator import DummyFileCreator
    try:
        host, _ = classify_host(text, host_spin="keep")
        deck = _safe(host_shrink, host)
    except DefectError:
        deck = "ERR:DefectError"
    with redirect_stdout(io.StringIO()):
        d = DummyFileCreator()._extract_shrink(text.splitlines(keepends=True), {})
    return {
        "kchoice": _safe(_shrink_record, text),
        "deck_edit": deck,
        "rs": _safe(_shrink, text),
        "settings": _extract_calculation_parameters(text).get("shrink_factor"),
        "dummy": {k: d.get(k) for k in ("k_points", "shrink_values")},
        "phon": _safe(_kpoints, text.splitlines()),
    }


def _decks():
    files = []
    for top in ("examples", "tests"):
        files += [(_rel(p), p) for p in sorted((REPO_ROOT / top).rglob("*.d12"))]
    return files


def _corpus_decks():
    if not CORPUS.is_dir():
        return []
    files = sorted(CORPUS.glob("*/*.d12"))
    assert len(files) >= CORPUS_DECK_FLOOR, "only %d corpus decks: is test/ mounted?" % len(files)
    return [(_rel(p), p) for p in files]


def _through_shrink(text):
    """What each reader reads, derived from shrink_record / mesh_factors."""
    rec = shrink.shrink_record(text)
    mesh = shrink.mesh_factors(rec)
    plain = shrink.mesh_factors(shrink.shrink_record("\n".join(ln.split("#")[0] for ln in text.split("\n"))))
    zero = bool(mesh) and int(rec[0][0]) == 0
    try:
        sf = {"k_points": int(rec[0][0]), "density": int(rec[0][1])} if rec and len(rec[0]) >= 2 else None
    except ValueError:
        sf = None
    want = {
        "kchoice": rec,
        "rs": list(plain[0]) if plain else None,
        "settings": sf,
        "phon": list(mesh[0]) if mesh else None,
        "deck_edit": None if not mesh else (list(mesh[0]) if zero else [mesh[0][0]]),
        "dummy": ({"k_points": "%d %d %d" % mesh[0], "shrink_values": "%d %d" % (int(rec[0][0]), mesh[1])}
                  if mesh and mesh[1] is not None else {"k_points": None, "shrink_values": None}),
    }
    return want


def _check_shrink(files):
    wrong = []
    for rel, path in files:
        text = path.read_text(errors="replace")
        got, want = _shrink_readings(text), _through_shrink(text)
        for reader in READERS:
            if reader == "deck_edit" and got[reader] == "ERR:DefectError":
                continue            # classify_host refuses the deck: host_shrink is never reached
            if got[reader] != json.loads(json.dumps(want[reader])):
                wrong.append(f"{rel} {reader}: {got[reader]!r} != {want[reader]!r}")
    return wrong


def test_shrink_readers_read_through_shrink_on_repo_decks():
    files = _decks()
    assert len(files) >= 100
    wrong = _check_shrink(files)
    print("[p4-shrink] repo decks: %d, differ: %d" % (len(files), len(wrong)))
    assert not wrong, wrong[:10]


def test_shrink_readers_read_through_shrink_on_corpus_decks():
    files = _corpus_decks()
    if not files:
        pytest.skip("test/ corpus not present")
    wrong = _check_shrink(files)
    print("[p4-shrink] corpus decks: %d, differ: %d" % (len(files), len(wrong)))
    assert not wrong, wrong[:10]


def test_one_shrink_record_per_deck():
    """host_shrink reads the whole deck now (block 3 before): equal while no deck has two SHRINK records."""
    two = [rel for rel, p in _decks() + _corpus_decks()
           if sum(ln.strip().upper() == "SHRINK" for ln in p.read_text(errors="replace").splitlines()[1:]) > 1]
    assert not two, two


# The readings of the hand-written decks (P4-shrink.json pins the dummy writer's 0 ISP record; P4-shrink-held
# the lower-case keyword and host_shrink's trailing comment and last-line record).
HAND_WANT = {
    "hand_0isp": {"kchoice": [["0", "8"], ["4", "4", "1"]], "deck_edit": [4, 4, 1], "rs": [4, 4, 1],
                  "settings": {"k_points": 0, "density": 8}, "phon": [4, 4, 1],
                  "dummy": {"k_points": "4 4 1", "shrink_values": "0 8"}},
    "hand_12_24": {"kchoice": [["12", "24"], ["END"]], "deck_edit": [12], "rs": [12, 12, 12],
                   "settings": {"k_points": 12, "density": 24}, "phon": [12, 12, 12],
                   "dummy": {"k_points": "12 12 12", "shrink_values": "12 24"}},
    "hand_lower": {"kchoice": [["12", "24"], ["END"]], "deck_edit": [12], "rs": [12, 12, 12],
                   "settings": {"k_points": 12, "density": 24}, "phon": [12, 12, 12],
                   "dummy": {"k_points": "12 12 12", "shrink_values": "12 24"}},
    "hand_double": {"kchoice": [["12", "24"], ["END"]], "deck_edit": [12], "rs": [12, 12, 12],
                    "settings": {"k_points": 12, "density": 24}, "phon": [12, 12, 12],
                    "dummy": {"k_points": "12 12 12", "shrink_values": "12 24"}},
    "hand_comment": {"kchoice": [["12", "24", "#", "mesh"], ["END"]], "deck_edit": [12], "rs": [12, 12, 12],
                     "settings": {"k_points": 12, "density": 24}, "phon": [12, 12, 12],
                     "dummy": {"k_points": "12 12 12", "shrink_values": "12 24"}},
    "hand_last": {"kchoice": None, "deck_edit": None, "rs": None, "settings": None, "phon": None,
                  "dummy": {"k_points": None, "shrink_values": None}},
}


@pytest.mark.parametrize("name", sorted(HAND))
def test_hand_written_decks(name):
    assert _shrink_readings(HAND[name]) == HAND_WANT[name]


def _pinned_changes():
    rows = []
    for stem in ("P4-shrink", "P4-shrink-held"):
        p = LISTED / f"{stem}.json"
        if p.is_file():
            rows += json.loads(p.read_text(encoding="utf-8"))["evidence"].get("changed_readings", [])
    return {(r["reader"], r["deck"]): (r["before"], r["after"]) for r in rows}


def test_shrink_readings_against_base():
    """Every reading that differs from step 0's base reading is a case of P4-shrink / P4-shrink-held."""
    base = _base()["decks"]
    pinned = _pinned_changes()
    files = [(rel, p.read_text(errors="replace")) for rel, p in _decks() + _corpus_decks()]
    files += sorted(HAND.items())
    unlisted, changed = [], 0
    for rel, text in files:
        got = _shrink_readings(text)
        for reader in READERS:
            if got[reader] == base[rel][reader]:
                continue
            changed += 1
            key = (READER_NAMES[reader], rel)
            if pinned.get(key) != (base[rel][reader], got[reader]):
                unlisted.append((key, base[rel][reader], got[reader]))
    print("[p4-shrink] decks %d, changed readings %d, pinned %d" % (len(files), changed, len(pinned)))
    assert not unlisted, unlisted[:10]
    assert changed == len(pinned)


_MONKH_PRINTED = re.compile(r"SHRINK\.\s*FACT\.\(MONKH\.\)\s*(\d+)\s+(\d+)\s+(\d+)")


def _output_beside(deck):
    for suffix in (".out", ".out.xz"):
        p = deck.with_name(deck.name[:-4] + suffix)
        if p.is_file():
            data = p.read_bytes()
            return (lzma.decompress(data) if suffix == ".out.xz" else data).decode("utf-8", "replace")
    return None


def test_zero_isp_records_read_as_crystal_printed():
    """Every deck with a ``0 ISP`` record and an output beside it: each reader's three factors (and the
    dummy writer's ISP) are the ones CRYSTAL printed (SHRINK. FACT.(MONKH.), SHRINKING FACTOR(GILAT NET))."""
    seen, wrong = 0, []
    for rel, path in _decks() + _corpus_decks():
        text = path.read_text(errors="replace")
        rec = shrink.shrink_record(text)
        if not shrink.mesh_factors(rec) or int(rec[0][0]) != 0:
            continue
        out = _output_beside(path)
        printed = shrink.MONKH.findall(out) if out else []
        if not printed:
            continue
        seen += 1
        want = [int(x) for x in printed[0]]
        got = _shrink_readings(text)
        gilat = shrink.GILAT.findall(out)
        for reader, value in (("rs", got["rs"]), ("phon", got["phon"]),
                              ("dummy", [int(x) for x in (got["dummy"]["k_points"] or "").split()])):
            if value != want:
                wrong.append((rel, reader, value, want))
        if gilat and got["dummy"]["shrink_values"] != "0 %s" % gilat[0]:
            wrong.append((rel, "dummy ISP", got["dummy"]["shrink_values"], gilat[0]))
        if got["deck_edit"] not in ("ERR:DefectError", want):
            wrong.append((rel, "deck_edit", got["deck_edit"], want))
    print("[p4-shrink] 0 ISP decks with a printed mesh: %d" % seen)
    assert seen >= 20
    assert not wrong, wrong[:10]


# -- part 3: the output forms -----------------------------------------------------------------------------

_BASE_PATTERNS = {      # kchoice.py:82-83 and orbitals/outfile.py:24 at the W10 base, character for character
    "MONKH": r"SHRINK\.\s*FACT\.\(MONKH\.\)\s*(\d+)\s+(\d+)\s+(\d+)",
    "GILAT": r"SHRINKING FACTOR\(GILAT NET\)\s*(\d+)",
    "MONK": r"SHRINK FACTORS\(MONK\.\)\s+(\d+)\s+(\d+)\s+(\d+)",
}


def test_output_patterns_moved_to_shrink():
    from mace.orbitals import kchoice, outfile
    for name, pattern in _BASE_PATTERNS.items():
        assert getattr(shrink, name).pattern == pattern
    assert kchoice._MONKH is shrink.MONKH
    assert kchoice._GILAT is shrink.GILAT
    assert outfile._SHRINK is shrink.MONK


def test_output_patterns_match_as_at_base(tmp_path):
    base = _base()["outputs"]
    files = _suite_outputs(tmp_path) + (_corpus_outputs() if CORPUS.is_dir() else [])
    wrong, hits = [], {"monkh": 0, "gilat": 0, "monk": 0}
    for rel, path in files:
        text = path.read_text(errors="replace")
        for key, pat in (("monkh", shrink.MONKH), ("gilat", shrink.GILAT), ("monk", shrink.MONK)):
            got = json.loads(json.dumps(pat.findall(text)))
            hits[key] += len(got)
            if got != base[rel][key]:
                wrong.append((rel, key))
    print("[p4-shrink] output lines matched: %s over %d outputs" % (hits, len(files)))
    assert not wrong, wrong[:10]


# -- part 4: the reader loads only when a reader is called ------------------------------------------------

@pytest.mark.parametrize("module, call", [
    ("mace.orbitals.kchoice", "mace.orbitals.kchoice.dimensionality_of(' SLAB CALCULATION\\n')"),
    ("mace.gui.batch", "mace.gui.batch.is_molecule(Path(%r))" % str(FIXTURES / "c2_cluster.out")),
])
def test_reader_loads_on_first_call(module, call):
    code = ("import sys\nfrom pathlib import Path\nimport %s\n"
            "M = 'mace.codes.crystal.dimensionality'\nprint(M in sys.modules)\n"
            "%s\nprint(M in sys.modules)\n" % (module, call))
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=minimal_env(PYTHONPATH=str(REPO_ROOT)),
                       text=True, capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["False", "True"]
