"""P2-D1: the CRYSTAL code's read side gives what the readers it delegates to give.

``mace/codes/crystal/read.py`` (``CrystalRead``) maps one existing code path per method onto the
``mace/core`` types; nothing is parsed twice and no reader changes. Each test runs one method over
one source and collects every disagreement, so a failure names the files: the example suite
(``examples/suite``, staged with its same-stem siblings as golden item 7 stages it) always runs; the
read-only ``test/`` corpus runs when it is bound (``$RO``) and skips otherwise (CI). Counts are
printed (``-s``), never asserted beyond "no disagreement".

Also here: the Brillouin-zone re-export ``mace/properties/band/bz.py`` and, once P2-D2's mixins
are merged, the composed ``CrystalBackend``.
"""
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from mace.core.identity import freeze
from mace.core.run import FERMI_SOURCES, Outcome
from mace.core.structure import Structure, StructureError

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SOURCES = ("suite", "corpus")
BZ_NAMES = ("reciprocal", "brillouin_zone", "cartesian", "inside")
# every bucket of completion_checker.initialize_buckets() that is a failure, with its error class
FAILED_BUCKETS = ("too_many_scf", "memory", "quota", "geometry_small_dist", "shrink_error", "linear_basis",
                  "scratch", "opt_unconverged", "potential", "screened_hybrid_odd", "screened_hybrid_spin",
                  "orbitals_no_files", "cube_empty")


# ------------------------------------------------------------------ sources

@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    """Every suite output and deck, each decompressed with its siblings into a folder of its own."""
    from corpus_golden import item_07
    base = tmp_path_factory.mktemp("suite")
    got = {"out": [], "deck": []}
    for i, (rel, kind) in enumerate(item_07._suite_files(REPO_ROOT)):
        ctx = SimpleNamespace(repo=REPO_ROOT, workdir=base / ("%03d" % i))
        got[kind].append(item_07._suite_copy(ctx, rel))
    assert got["out"] and got["deck"]
    return got


def _corpus():
    from helpers import require_corpus
    root = require_corpus()
    if not any(root.iterdir()):
        pytest.skip("test/ is an empty mount point: run under $RO to bind the corpus")
    return root


def _outputs(source, request):
    if source == "suite":
        return request.getfixturevalue("suite")["out"]
    return sorted(_corpus().rglob("*.out"))


def _decks(source, request):
    if source == "suite":
        return request.getfixturevalue("suite")["deck"]
    root = _corpus()
    return sorted(root.rglob("*.d12")) + sorted(root.rglob("*.d3"))


def _name(p):
    return "%s/%s" % (p.parent.name, p.name)


def _report(title, failures, counts=None):
    print("\n%s: %d failures" % (title, len(failures)))
    for k, v in sorted((counts or {}).items(), key=lambda kv: str(kv[0])):
        print("  %s: %s" % (k, v))
    for f in failures[:40]:
        print("  FAIL", f)
    assert not failures, "%d disagreements, first: %s" % (len(failures), failures[:5])


@pytest.fixture(scope="module")
def R():
    from mace.codes.crystal.read import CrystalRead
    return CrystalRead()


# ------------------------------------------------------------------ expected values (the readers, direct)

def _expected_kind(p):
    """completion_checker's subtype as mace analyze reads it, for a CRYSTAL output; a KINDS name or None."""
    from mace.core.calc_types import KINDS
    from mace.utils import db_build
    from mace.utils.property_extractor import _output_calc_type
    if not db_build.is_crystal_output(p):
        return None
    try:
        kind = _output_calc_type(p)
    except Exception:
        return None
    return kind if kind in KINDS else None


def _expected_status(bucket):
    """The §1.2 table, written out: (Outcome value, error class)."""
    from mace.completion_checker import COMPLETED_BUCKETS
    if bucket in COMPLETED_BUCKETS:
        return ("completed", None)
    if bucket == "ongoing":
        return ("running", None)
    if bucket == "unknown":
        return ("unknown", None)
    if bucket in ("stopped", "time"):
        return ("stopped", bucket)
    assert bucket in FAILED_BUCKETS, bucket
    return ("failed", bucket)


def _whole(v):
    return v if type(v) is int and v >= 0 else None


def _energy_rule(res, text=""):
    """(energy_ev, scf_cycles, step): the energy is the reported final energy (ruling A1:
    ``mace.properties.headline`` over the property extractor's energy reading of the output) when it
    has one; else the last optimization point with an energy, else the last cycle of the last SCF block
    that has one. The cycles are the last point's, else CRYSTAL's own cycle number of that last cycle,
    unknown (None) when an ``SCF ENDED`` line prints ``CYCLES ***`` (ruling A9), else nothing."""
    from mace.constants import HARTREE_TO_EV
    pts = [p for p in res.get("points") or [] if p.get("energy_au") is not None]
    if pts:
        e, cyc, step = pts[-1]["energy_au"], pts[-1].get("scf_cycles"), "points"
    else:
        blocks = [b for b in (res.get("scf") or {}).get("detail") or [] if b.get("cycles")]
        if not blocks:
            e, cyc, step = None, None, "none"
        else:
            last = blocks[-1]["cycles"][-1]
            e, cyc, step = last.get("etot"), last.get("cyc"), "scf.detail"
    if text:
        from mace.codes.crystal.detect import mechanics_reference_text
        from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
        from mace.properties import headline
        try:
            final = headline.final_energy(CrystalPropertyExtractor(db_path=None, enable_tracking=False)
                                          ._extract_energy_properties(mechanics_reference_text(text)))[0]
        except ValueError:
            final = None
        if final is not None:
            e, step = final, "headline"
        if re.search(r"== SCF ENDED[^\n]*CYCLES\s+\*+\s*\n", text):
            cyc = None
    if step == "none":
        return None, None, step
    ev = None if e is None else float(e) * HARTREE_TO_EV
    if ev is not None and not math.isfinite(ev):
        ev = None
    return ev, _whole(cyc), step


def _same(a, b):
    if a == b:
        return True
    try:
        return json.dumps(a, sort_keys=True, default=repr) == json.dumps(b, sort_keys=True, default=repr)
    except (TypeError, ValueError):
        return False


def _close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is b
    return len(a) == len(b) and all(
        (x is None and y is None) or (x is not None and y is not None and all(abs(u - v) <= tol for u, v in zip(x, y)))
        for x, y in zip(a, b))


# ------------------------------------------------------------------ 1. outputs

@pytest.mark.parametrize("source", SOURCES)
def test_claims_output(R, source, request):
    from mace.codes import HEAD_BYTES
    from mace.utils import db_build
    assert HEAD_BYTES >= db_build.EDGE      # for_output's head always holds the banner window
    fails, n = [], Counter()
    for p in _outputs(source, request):
        data = p.read_bytes()
        want = db_build.is_crystal_output(p)
        n[want] += 1
        for head in (data[:db_build.EDGE], data[:HEAD_BYTES]):
            if R.claims_output(p, head) is not want:
                fails.append((_name(p), want))
    _report("claims_output %s" % source, fails, {"claimed": n[True], "not claimed": n[False]})


@pytest.mark.parametrize("source", SOURCES)
def test_calc_kind_of_output(R, source, request):
    fails, n = [], Counter()
    for p in _outputs(source, request):
        want = _expected_kind(p)
        got = R.calc_kind_of_output(p, p.read_text(errors="ignore"))
        n[got] += 1
        if got != want:
            fails.append((_name(p), got, want))
    _report("calc_kind_of_output %s" % source, fails, n)


def test_classify_table_pins_every_bucket():
    from mace.codes.crystal.read import bucket_outcome
    from mace.completion_checker import COMPLETED_BUCKETS, initialize_buckets
    buckets = set(initialize_buckets())
    assert buckets == set(COMPLETED_BUCKETS) | {"ongoing", "unknown", "stopped", "time"} | set(FAILED_BUCKETS)
    for bucket in buckets:
        status, error_class = bucket_outcome(bucket)
        assert (status, error_class) == _expected_status(bucket), bucket
        Outcome(status)


@pytest.mark.parametrize("source", SOURCES)
def test_classify(R, source, request):
    from mace.completion_checker import categorize_output_file
    fails, n = [], Counter()
    for p in _outputs(source, request):
        want = _expected_status(categorize_output_file(p)[0])
        got = R.classify(p)
        n[got[0]] += 1
        if got != want:
            fails.append((_name(p), got, want))
    _report("classify %s" % source, fails, n)


@pytest.mark.parametrize("source", SOURCES)
def test_facts(R, source, request):
    from mace.completion_checker import categorize_output_file
    from mace.utils import out_convergence
    fails, energies, steps = [], Counter(), Counter()
    for p in _outputs(source, request):
        f = R.facts(p)
        res = out_convergence.parse(p)
        status, error_class = _expected_status(categorize_output_file(p)[0])
        kind = _expected_kind(p)
        ev, cycles, step = _energy_rule(res, p.read_text(errors="ignore"))
        want = {"outcome": Outcome(status), "calc_kind": kind, "error_class": error_class, "energy_ev": ev,
                "scf_cycles": cycles, "final_structure": None}
        got = {k: getattr(f, k) for k in want}
        if got != want:
            fails.append((_name(p), {k: (got[k], want[k]) for k in want if got[k] != want[k]}))
        if f.raw != freeze(res):
            fails.append((_name(p), "raw"))
        steps[step] += 1
        if ev is not None:
            energies[(kind, step)] += 1
        else:
            energies[(kind, "no energy")] += 1
    _report("facts %s (energies per calc kind and rule step)" % source, fails,
            dict(energies, **{"step " + k: v for k, v in steps.items()}))


@pytest.mark.parametrize("source", SOURCES)
def test_final_structure(R, source, request):
    from mace.utils import ion_fragments as F
    fails, n = [], defaultdict(list)
    for p in _outputs(source, request):
        got = F.final_structure(p.read_text(errors="replace"))
        want = None
        if got is None:
            n["reader None"].append(_name(p))
        else:
            try:
                want = Structure.from_cell([F.ATOMIC_NUMBER[s] for s in got["symbols"]], got["xyz"], got["cell"],
                                           pbc=tuple(i in got["periodic_dirs"] for i in range(3)))
                n["read"].append(_name(p))
            except StructureError as exc:
                n["StructureError"].append("%s (%s)" % (_name(p), exc))
            except KeyError as exc:
                n["KeyError"].append("%s (%s)" % (_name(p), exc))
        s = R.final_structure(p)
        if (s is None) != (want is None) or (s is not None and (
                s.numbers != want.numbers or s.pbc != want.pbc or s.positions != want.positions
                or s.lattice != want.lattice)):
            fails.append(_name(p))
    counts = {k: len(v) for k, v in n.items()}
    for k in ("StructureError", "KeyError"):
        if n.get(k):
            counts[k + " files"] = n[k]
    _report("final_structure %s" % source, fails, counts)


@pytest.mark.parametrize("source", SOURCES)
def test_fermi(R, source, request):
    from mace.gui.results import _fermi_ev
    fails, n = [], Counter()
    for p in _outputs(source, request):
        f = R.fermi(p)
        want = _fermi_ev(p, p)
        n[f.source] += 1
        if f.energy_ev != want or f.source not in FERMI_SOURCES or (f.energy_ev is None) != (f.source == "unknown"):
            fails.append((_name(p), f.energy_ev, f.source, want))
    _report("fermi %s" % source, fails, n)


# ------------------------------------------------------------------ 2. decks

@pytest.mark.parametrize("source", SOURCES)
def test_claims_input(R, source, request):
    refused = [_name(p) for p in _decks(source, request) if not R.claims_input(p, p.read_text(errors="replace"))]
    _report("claims_input %s (refused decks)" % source, refused)


@pytest.mark.parametrize("source", SOURCES)
def test_calc_kind_of_input(R, source, request):
    from mace.submission import site
    fails, n = [], Counter()
    for p in _decks(source, request):
        got = R.calc_kind_of_input(p, p.read_text(errors="replace"))
        want = site.deck_calc_type(p)
        n[got] += 1
        if got != want:
            fails.append((_name(p), got, want))
    _report("calc_kind_of_input %s" % source, fails, n)


def _lattice_letter(p):
    """The lattice letter of a deck's group as read_d12 expands it ("P" for group 1 of a slab or polymer),
    "edited" for a deck whose block-1 records change the geometry, "?" when it cannot be read."""
    from mace.gui.structures import read_d12
    try:
        payload = read_d12(p)
    except Exception:
        return "?"
    source = payload.get("source") or {}
    if source.get("geometry_edits"):
        return "edited"
    sg = source.get("deck_spacegroup")
    if payload.get("dimensionality") != "CRYSTAL":
        return "P" if sg == 1 else "?"
    from ase.spacegroup import Spacegroup
    return Spacegroup(int(sg)).symbol[0].upper()


@pytest.mark.parametrize("source", SOURCES)
def test_kmesh_of(R, source, request):
    pytest.importorskip("ase")
    from mace.orbitals import kchoice
    from mace.submission import resources_suggest
    fails, letters, cells = [], Counter(), Counter()
    for p in _decks(source, request):
        if p.suffix.lower() != ".d12":
            continue
        text = p.read_text(errors="replace")
        km = R.kmesh_of(p)
        rec = kchoice._shrink_record(text)
        if not rec or not rec[0]:
            if km is not None:
                fails.append((_name(p), "a KMesh without SHRINK"))
            continue
        if km is None:
            fails.append((_name(p), "no KMesh"))
            continue
        shrink = resources_suggest._shrink(text)
        if [km.grid[i] for i in range(3) if km.pbc[i]] != [shrink[i] for i in range(3) if km.pbc[i]]:
            fails.append((_name(p), "grid", km.grid, shrink))
        if any(km.grid[i] != 1 for i in range(3) if not km.pbc[i]):
            fails.append((_name(p), "grid on a non-periodic axis", km.grid))
        if len(rec[0]) >= 2 and km.gilat != kchoice.parent_isp(d12_text=text):
            fails.append((_name(p), "gilat", km.gilat))
        if km.shift != (0, 0, 0) or km.rule != "crystal:shrink" or km.spacing is not None:
            fails.append((_name(p), "shift/rule/spacing", km.shift, km.rule, km.spacing))
        letter = _lattice_letter(p)
        letters[letter] += 1
        if letter != "P":
            if km.cell is not None:
                fails.append((_name(p), "a cell for lattice %s" % letter))
            cells["None (%s)" % letter] += 1
        else:
            s = R.input_structure(p)
            if km.cell != s.lattice:
                fails.append((_name(p), "cell", km.cell, s.lattice))
            cells["cell (P)"] += 1
    _report("kmesh_of %s (lattice letters; cells)" % source, fails, dict(letters, **cells))


@pytest.mark.parametrize("source", SOURCES)
def test_intent_from_input(R, source, request):
    from mace.utils.calc_detection import is_two_component_deck
    d12 = str(REPO_ROOT / "Crystal_d12")
    if d12 not in sys.path:
        sys.path.insert(0, d12)
    from mace.codes.crystal.d12.d12_parsers import CrystalInputParser
    fails, n, no_method = [], Counter(), Counter()
    for p in _decks(source, request):
        if p.suffix.lower() != ".d12":
            continue
        text = p.read_text(errors="replace")
        two_c = is_two_component_deck(text)
        it = R.intent_from_input(p)
        try:
            parsed = CrystalInputParser(str(p)).parse()
        except Exception as exc:
            n["parser %s" % type(exc).__name__] += 1
            want = "2c" if two_c else "collinear"
            if it.method is not None or it.spin_mode != want:
                fails.append((_name(p), it.method, it.spin_mode, want))
            continue
        want = "2c" if two_c else ("collinear" if parsed.get("spin_polarized") else "closed")
        if it.spin_mode != want:
            fails.append((_name(p), "spin_mode", it.spin_mode, want))
        if it.kmesh != R.kmesh_of(p) or it.charge is not None or it.n_unpaired is not None:
            fails.append((_name(p), "kmesh/charge/n_unpaired"))
        n[it.spin_mode] += 1
        want_method = _expected_method(parsed)
        if it.method != want_method:
            fails.append((_name(p), "method", it.method, want_method))
        if it.method is None:
            no_method["%s%s" % (parsed.get("functional"), "+D" if parsed.get("dispersion") else "")] += 1
        else:
            n["method %s" % it.method.name + ("+%s" % it.method.dispersion if it.method.dispersion else "")] += 1
    _report("intent_from_input %s" % source, fails, dict(n, **{"method None: %s" % k: v for k, v in no_method.items()}))


def _expected_method(parsed):
    """``mace.methods.descriptor`` of the deck's functional, with ``-D3`` for a dispersion-corrected one
    that is not a 3c composite and does not end in ``-D3`` already (P2-D1's rule, pinned by the table)."""
    from mace.methods import descriptor
    functional = parsed.get("functional")
    if not isinstance(functional, str) or not functional.strip():
        return None
    base = descriptor(functional)
    if parsed.get("dispersion") and not functional.strip().upper().endswith("-D3") and \
            (base is None or base.composite is None):
        return descriptor(functional + "-D3")
    return base


def test_intent_method_table(R, tmp_path):
    """The ``-D3`` rule on hand-written decks: a DFTD3 block adds the suffix once, a ``-D3`` keyword gets
    no second one, a 3c composite none, a plain hybrid none (tests/data/crystal_intent_methods.json)."""
    from mace.methods import descriptor
    table = json.loads((HERE / "data" / "crystal_intent_methods.json").read_text())
    fails = []
    for case in table["cases"]:
        deck = tmp_path / ("%s.d12" % case["id"])
        deck.write_text(table["deck"].format(dft=case["dft"]))
        method = R.intent_from_input(deck).method
        want = descriptor(case["descriptor"])
        assert want is not None, case["id"]
        got = None if method is None else (method.name, method.dispersion)
        if method != want or got != (case["name"], case["dispersion"]):
            fails.append((case["id"], got, (case["name"], case["dispersion"])))
    assert not fails, fails
    assert len(table["cases"]) >= 4


def test_intent_from_a_d3_raises(R, suite):
    d3 = next(p for p in suite["deck"] if p.suffix == ".d3")
    with pytest.raises(ValueError, match="a .d3 deck has no method of its own"):
        R.intent_from_input(d3)


# ------------------------------------------------------------------ 3. B2 on foreign files

FOREIGN = {
    "qe": "&CONTROL\n  calculation = 'scf'\n  prefix = 'si'\n/\n&SYSTEM\n  ibrav = 0, nat = 2, ntyp = 1\n/\n"
          "&ELECTRONS\n/\nATOMIC_SPECIES\nSi 28.086 Si.pbe-n-rrkjus_psl.1.0.0.UPF\nK_POINTS automatic\n4 4 4 0 0 0\n",
    "lammps": "units metal\natom_style atomic\nread_data data.lmp\npair_style lj/cut 2.5\npair_coeff * * 1 1\nrun 100\n",
    "cif": "data_Si\n_cell_length_a 5.43\n_cell_length_b 5.43\n_cell_length_c 5.43\n_symmetry_space_group_name_H-M "
           "'F d -3 m'\nloop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
           "Si 0 0 0\n",
    "xyz": "2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n",
    "joblog": "SLURM_JOB_ID=1234\nmodule load CRYSTAL/23\nStarting Pcrystal on 4 nodes\nJob finished\n",
    "empty": "",
}


def _foreign(tmp_path):
    paths = []
    for key, text in FOREIGN.items():
        for suffix in (".d12", ".d3", ".out", ".in"):
            p = tmp_path / (key + suffix)
            p.write_text(text)
            paths.append(p)
    rand = random.Random(20261029).getrandbits(8 * 1024).to_bytes(1024, "little")
    for suffix in (".d12", ".d3", ".out"):
        p = tmp_path / ("random" + suffix)
        p.write_bytes(rand)
        paths.append(p)
    folder = tmp_path / "folder.d12"
    folder.mkdir()
    return paths + [folder, tmp_path / "folder.out", tmp_path / "missing.out", tmp_path / "missing.d3"]


def test_recognition_is_total_on_foreign_files(R, tmp_path):
    (tmp_path / "folder.out").mkdir()
    fails = []
    for p in _foreign(tmp_path):
        head = p.read_bytes() if p.is_file() else b""
        text = head.decode("utf-8", "replace")
        for what, call, want in (
                ("claims_output", lambda: R.claims_output(p, head), False),
                ("claims_output str head", lambda: R.claims_output(p, text), False),
                ("claims_output None head", lambda: R.claims_output(p, None), False),
                ("claims_input", lambda: R.claims_input(p, text), False),
                ("claims_input None text", lambda: R.claims_input(p, None), False),
                ("calc_kind_of_input", lambda: R.calc_kind_of_input(p, text), None),
                ("calc_kind_of_input None", lambda: R.calc_kind_of_input(None, None), None),
                ("calc_kind_of_output", lambda: R.calc_kind_of_output(p, text), None),
                ("calc_kind_of_output None", lambda: R.calc_kind_of_output(None, None), None)):
            try:
                got = call()
            except Exception as exc:     # B2: never raises
                fails.append((p.name, what, "raised %r" % exc))
                continue
            if got is not want:
                fails.append((p.name, what, got))
    _report("B2 on foreign files", fails)


# ------------------------------------------------------------------ 4. input_structure

def test_input_structure(R, suite):
    pytest.importorskip("ase")
    from mace.gui.structures import read_d12
    fails, n = [], Counter()
    for p in suite["deck"]:
        if p.suffix != ".d12":
            continue
        s = R.input_structure(p)
        try:
            payload = read_d12(p)
        except ValueError:
            n["unread"] += 1
            if s is not None:
                fails.append((_name(p), "a structure from an unreadable deck"))
            continue
        want = Structure.from_cell(payload["numbers"], payload["cart"], payload["cell"], pbc=tuple(payload["pbc"]))
        n[payload["dimensionality"]] += 1
        if s is None or s.numbers != want.numbers or s.pbc != want.pbc or not _close(s.positions, want.positions) \
                or not _close(s.lattice, want.lattice):
            fails.append(_name(p))
        elif ("code", "crystal") not in s.provenance:
            fails.append((_name(p), "provenance", s.provenance))
    _report("input_structure suite", fails, n)


# ------------------------------------------------------------------ 5. extract

def _extract_files(source, request):
    if source == "suite":
        return request.getfixturevalue("suite")["out"]
    root = _corpus()
    picks = []
    for d in sorted(x for x in root.iterdir() if x.is_dir()):
        outs = sorted(d.rglob("*.out"))
        if outs:
            picks.append(outs[0])
    return picks


@pytest.mark.parametrize("source", SOURCES)
def test_extract(R, source, request, tmp_path, monkeypatch, capsys):
    from mace.utils.property_extractor import CrystalPropertyExtractor
    files = _extract_files(source, request)
    monkeypatch.chdir(tmp_path)
    fails, masked = [], Counter()
    had = {db for p in files for db in (tmp_path / "materials.db", p.parent / "materials.db") if db.exists()}
    t0 = time.perf_counter()
    for p in files:
        got = R.extract(p, "m-1", "c-1")
        a = CrystalPropertyExtractor(enable_tracking=False).extract_all_properties(Path(p), "m-1", "c-1")
        b = CrystalPropertyExtractor(enable_tracking=False).extract_all_properties(Path(p), "m-1", "c-1")
        mask = {k for k in set(a) | set(b) if not _same(a.get(k), b.get(k))}
        masked.update(mask)
        if set(got) != set(a):
            fails.append((_name(p), "keys", sorted(set(got) ^ set(a))))
        bad = sorted(k for k in set(got) & set(a) if k not in mask and not _same(got[k], a[k]))
        if bad:
            fails.append((_name(p), bad))
        for db in (tmp_path / "materials.db", p.parent / "materials.db"):
            if db.exists() and db not in had:      # a corpus folder may hold one of its own
                fails.append((_name(p), "a new %s" % db))
    wall = time.perf_counter() - t0
    capsys.readouterr()                  # the extractor's own progress lines
    _report("extract %s (%d files, %.1f s)" % (source, len(files), wall), fails,
            {"masked " + k: v for k, v in masked.items()})


# ------------------------------------------------------------------ 6. find_sibling, extractor_script

def test_find_sibling_and_extractor_script(R, suite):
    from mace.properties import registry
    assert R.extractor_script() == registry.EXTRACTOR_SCRIPT == "crystal_property_extractor.py"
    fails, n = [], Counter()
    for p in suite["out"]:
        for kind in ("BAND", "DOSS", "d12", "d3"):
            got = R.find_sibling(p, kind)
            if got != registry.find_sibling(p, registry.Sibling(kind=kind)):
                fails.append((_name(p), kind, got))
            if got is not None:
                n[kind] += 1
        kind = _expected_kind(p)
        if kind in ("BAND", "DOSS") and (p.parent / (p.stem + ".%s.DAT" % kind)).is_file():
            if R.find_sibling(p, kind) != p.parent / (p.stem + ".%s.DAT" % kind):
                fails.append((_name(p), "own %s.DAT" % kind))
        for deck in (".d12", ".d3"):
            if p.with_suffix(deck).is_file() and R.find_sibling(p, deck[1:]) is None:
                fails.append((_name(p), "own " + deck))
    _report("find_sibling suite", fails, n)


# ------------------------------------------------------------------ 7. the Brillouin-zone re-export

def test_bz_names_are_the_d3_bz_objects():
    from mace.properties.band import bz
    assert tuple(bz.__all__) == BZ_NAMES
    for name in BZ_NAMES:
        assert name in dir(bz)
        assert getattr(bz, name) is getattr(sys.modules["mace.codes.crystal.d3.d3_bz"], name)
    for name in ("structure_of", "printed_cell", "seekpath_points", "bz_view", "output_for", "plot_bz",
                 "kp_label_tex", "no_such_name"):
        with pytest.raises(AttributeError):
            getattr(bz, name)


def test_bz_import_loads_nothing_until_a_name_is_used():
    from helpers import minimal_env
    code = ("import json, sys\n"
            "d3 = %r\n"
            "import mace.properties.band.bz as bz\n"
            "m = 'mace.codes.crystal.d3.d3_bz'\n"
            "before = {'d3_bz': m in sys.modules, 'numpy': 'numpy' in sys.modules, 'path': d3 in sys.path}\n"
            "f = bz.brillouin_zone\n"
            "after = {'d3_bz': m in sys.modules, 'numpy': 'numpy' in sys.modules, 'path': d3 in sys.path,\n"
            "         'same': f is sys.modules[m].brillouin_zone}\n"
            "print(json.dumps([before, after]))\n") % str(REPO_ROOT / "Crystal_d3")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=minimal_env(PYTHONPATH=str(REPO_ROOT)),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    before, after = json.loads(r.stdout.strip().splitlines()[-1])
    assert before == {"d3_bz": False, "numpy": False, "path": False}
    assert after == {"d3_bz": True, "numpy": True, "path": False, "same": True}


# ------------------------------------------------------------------ 8. the composed backend

STUBS = {"restart_artifacts": ("P6-B", (None,), {})}


@pytest.fixture(scope="module")
def backend():
    import importlib.util
    try:
        present = importlib.util.find_spec("mace.codes.crystal.site") is not None
    except ModuleNotFoundError:
        present = False
    if not present:
        pytest.skip("P2-D2's mixins are not merged yet (no mace/codes/crystal/site.py)")
    import mace.codes
    return mace.codes.get("crystal")


def test_backend_record_and_facets(backend):
    from mace.codes.base import CodeBackend, has_facet
    from mace.codes.crystal.backend import CrystalBackend, CrystalModel
    from mace.workflow.common.constants import SETUP_CALC_GROUPS
    assert type(backend) is CrystalBackend and backend.name == "crystal" and backend.label == "CRYSTAL"
    assert isinstance(backend, CodeBackend)
    assert has_facet(backend, "electronic") and not has_facet(backend, "dynamics")
    caps = backend.capabilities
    assert caps is backend.capabilities
    assert caps.schema == "legacy" and caps.drive == "batch"
    assert caps.setup_groups == SETUP_CALC_GROUPS
    assert type(caps.domain) is frozenset and type(caps.facets) is frozenset
    assert caps.domain == caps.facets == frozenset({"electronic"})
    assert backend.model.kind == caps.model_kind == "gaussian-basis"
    assert "M6" in CrystalModel.__doc__ and "No production caller" in CrystalModel.__doc__
    m = backend.model
    assert m.describe(None)["basis_set"] is None and m.refusals(None, None) == [] and len(m.licenses()) == 9 and m.choices(None, None)


def test_setup_groups_are_passed_by_name():
    import ast
    tree = ast.parse((REPO_ROOT / "mace" / "codes" / "crystal" / "backend.py").read_text())
    kw = [k for node in ast.walk(tree) if isinstance(node, ast.Call) for k in node.keywords if k.arg == "setup_groups"]
    assert len(kw) == 1 and isinstance(kw[0].value, ast.Name) and kw[0].value.id == "SETUP_CALC_GROUPS"
    assert not any(isinstance(n, ast.Tuple) and n.elts and all(isinstance(e, ast.Tuple) for e in n.elts)
                   for n in ast.walk(tree))


@pytest.mark.parametrize("member", sorted(STUBS))
def test_stubs_name_their_owner(backend, member):
    owner, args, kwargs = STUBS[member]
    with pytest.raises(NotImplementedError, match=owner):
        getattr(backend, member)(*args, **kwargs)


def test_output_for_is_the_deck_s_out(backend):
    # the path the queue callback's _own_output builds (mace/queue/manager.py): <input stem>.out
    assert backend.output_for(Path("x.d12")) == Path("x.out")


#: The handler names recovery_config.yaml gives (the ``_handler`` methods of ErrorRecoveryEngine at the W14 base).
HANDLER_NAMES = {"fixk_handler", "memory_handler", "convergence_handler", "timeout_handler",
                 "opt_fresh_start_handler", "finalrun_loop_handler", "cleanup_handler"}


def test_recovery_handlers_are_todays_methods(backend):
    """``recovery_handlers()`` maps each handler name to the engine's own method (the same function
    object), and the names a recovery configuration may give are still those."""
    from mace.recovery.recovery import ErrorRecoveryEngine
    handlers = backend.recovery_handlers()
    assert set(handlers) == HANDLER_NAMES
    for name, fn in handlers.items():
        assert fn is getattr(ErrorRecoveryEngine, name), name
    scan = {name for name in dir(ErrorRecoveryEngine)
            if name.endswith("_handler") and callable(getattr(ErrorRecoveryEngine, name))}
    assert ErrorRecoveryEngine.known_handlers() == scan == HANDLER_NAMES
    # the names come from a module that imports no recovery engine (known_handlers reads them)
    from helpers import minimal_env
    code = ("import sys, mace.codes.crystal.recovery.handlers as h; "
            "print(sorted(h.HANDLER_NAMES), 'mace.recovery.recovery' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=minimal_env(PYTHONPATH=str(REPO_ROOT)),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "%s False" % sorted(HANDLER_NAMES)


def test_versions_and_for_output(backend, suite):
    import mace.codes
    assert backend.detect_version("x") is None
    assert backend.version_key("23 v1.0.1") == (23, 1, 0, 1)
    assert mace.codes.for_output(suite["out"][0]) is backend      # smoke only: for_output falls back to crystal


def test_package_import_leaves_the_backend_out():
    from helpers import minimal_env
    code = "import sys, mace.codes.crystal; print('mace.codes.crystal.backend' in sys.modules)"
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=minimal_env(PYTHONPATH=str(REPO_ROOT)),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"
