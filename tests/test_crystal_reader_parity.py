"""Reader parity pins: the property extractor, `codes.get("crystal").facts` (over `out_convergence`) and
`mace.defects.outputs` read the same CRYSTAL outputs today; where they disagree, this file records it.

P3 does not route the seven remaining readers (cluster/progress, defects/outputs, phonopy_bridge
collect|parent|nac, seekpath_interface, ion_fragments): none has a backend method that is the same call.
These pins are what P3-C and P4 start from when they unify readers (DUPLICATES D6, D14, D24).

Compared for every `.out` of examples/suite (always; decompressed copies) and of test/ (when present):
  energy            the reported final energy of the extractor's keys (`mace.properties.headline.final_energy`:
                    `total_energy_corrected_au` when present, else `total_energy_au`), in eV, vs `facts().energy_ev`
  scf_cycles_facts  extractor `scf_cycles` vs `facts().scf_cycles`
  scf_cycles_defects  extractor `scf_cycles` vs `defects.outputs.scf_cycles(text)` (last '== SCF ENDED')
  opt_cycles        OPT files: extractor `optimization_cycles` vs `out_convergence.parse(p)["opt"]["end"]["points"]`
  opt_converged     OPT files: extractor `optimization_converged` vs the parse (OPT END - CONVERGED, or a
                    CONVERGENCE TESTS SATISFIED line)
and D24: `seekpath_interface._six_numbers` and `out_convergence._six` have the same body.

Pins (tests/data/crystal_reader_parity.json): per root and comparison, the files that disagree and the
two values. Suite: exact. Corpus (gitignored, grows): a pinned file must still disagree with the same
pair; new disagreements are printed, not failed. Regenerate: MACE_REGEN_READER_PARITY=1 (suite under any
run, corpus when test/ is present; each writes only its own root).

Recorded differences (one line per cause):
  energy (suite 0, corpus 3 of 707): since P4-C5 (ruling A1) facts() reports the extractor's final energy
    (the corrected total where the run has one) whenever the extractor reads an energy, so the two agree.
    - no TOTAL ENERGY(DFT) line (corpus 3: killed or failed runs): the extractor has none; facts() takes
      the last SCF cycle's ETOT.
  scf_cycles_facts (suite 4, corpus 3): the extractor reads the last SCF, facts() the last optimization
    point's cycles (suite 4: EOS/QHA runs that continue after OPT END); corpus 3: killed runs without a
    TOTAL ENERGY(DFT) line (extractor None). CRYSTAL's CYCLES *** (above 999) is None in both (corpus 2).
  scf_cycles_defects (suite 6, corpus 52): an OPT prints '== SCF ENDED' only for its first point, so
    defects.outputs reads the first point's cycles, the extractor the last point's (suite 6, corpus 51);
    corpus 1: no '== SCF ENDED' at all (defects None).
  opt_cycles (suite 6, corpus 47): the extractor takes the first 'CONVERGENCE TESTS SATISFIED AFTER n'
    line; FINALRUN restarts print it again, and OPT END's POINTS (parse) is the whole run's count (more by
    the restarts' points). A candidate bug for P4.
  opt_converged: no difference (suite 7 of 7, corpus 122 of 122 agree).
"""
import ast
import contextlib
import inspect
import io
import json
import os
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PINS = REPO_ROOT / "tests" / "data" / "crystal_reader_parity.json"
REGEN = os.environ.get("MACE_REGEN_READER_PARITY") == "1"
COMPARISONS = ("energy", "scf_cycles_facts", "scf_cycles_defects", "opt_cycles", "opt_converged")
MIN_CORPUS = 700


def _extractor():
    from mace.utils.property_extractor import CrystalPropertyExtractor
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    x.run_derived = False
    return x


def _records(files, rel):
    """{comparison: {"agree": n, "differ": {id: [a, b]}}} over FILES (id = path relative to REL)."""
    from mace import codes
    from mace.constants import HARTREE_TO_EV
    from mace.defects import outputs as dout
    from mace.properties import headline
    from mace.utils import out_convergence
    backend = codes.get("crystal")
    x = _extractor()
    res = {c: {"agree": 0, "differ": {}} for c in COMPARISONS}

    def put(cmp, fid, a, b, same):
        if same:
            res[cmp]["agree"] += 1
        else:
            res[cmp]["differ"][fid] = [a, b]

    for p in files:
        fid = p.relative_to(rel).as_posix()
        with contextlib.redirect_stdout(io.StringIO()):
            props = {k: v for k, v in x.extract_all_properties(p).items() if not k.startswith("_")}
        facts = backend.facts(p)
        text = p.read_text(errors="ignore")
        final = headline.final_energy(props)[0]
        ea, eb = None if final is None else final * HARTREE_TO_EV, facts.energy_ev
        put("energy", fid, None if ea is None else round(ea, 9), None if eb is None else round(eb, 9),
            (ea is None and eb is None) or (ea is not None and eb is not None and abs(ea - eb) <= 1e-6))
        ca, cf, cd = props.get("scf_cycles"), facts.scf_cycles, dout.scf_cycles(text)
        put("scf_cycles_facts", fid, ca, cf, ca == cf)
        put("scf_cycles_defects", fid, ca, cd, ca == cd)
        if props.get("calculation_type") == "OPT":
            res_conv = out_convergence.parse(p)
            end = (res_conv.get("opt") or {}).get("end") or {}
            pts = end.get("points")
            conv = bool("OPT END - CONVERGED" in (end.get("text") or "")
                        or (res_conv.get("opt") or {}).get("satisfied"))
            oc = props.get("optimization_cycles")
            put("opt_cycles", fid, oc, pts, oc == pts)
            ocv = props.get("optimization_converged")
            put("opt_converged", fid, ocv, conv, ocv == conv)
    for c in COMPARISONS:
        res[c]["differ"] = dict(sorted(res[c]["differ"].items()))
    return res


def _load_pins():
    return json.loads(PINS.read_text(encoding="utf-8")) if PINS.is_file() else {}


def _save(root, rec):
    pins = _load_pins()
    pins[root] = rec
    PINS.write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _report(root, rec, n, secs):
    print("[reader-parity] %s: %d outputs, %.0f s" % (root, n, secs))
    for c in COMPARISONS:
        print("[reader-parity]   %s: %d agree, %d differ" % (c, rec[c]["agree"], len(rec[c]["differ"])))


REGEN_HINT = ("if intended: rerun with MACE_REGEN_READER_PARITY=1, review the JSON diff, and update the "
              "docstring's per-cause counts")


def _differ_message(c, now, pinned):
    """The added, removed and changed ids of comparison C with their value pairs, then REGEN_HINT."""
    lines = ["%s: the files that disagree changed" % c]
    lines += ["  added %s: now %s" % (k, now[k]) for k in sorted(set(now) - set(pinned))]
    lines += ["  removed %s: pinned %s" % (k, pinned[k]) for k in sorted(set(pinned) - set(now))]
    lines += ["  changed %s: pinned %s, now %s" % (k, pinned[k], now[k])
              for k in sorted(set(now) & set(pinned)) if now[k] != pinned[k]]
    return "\n".join(lines + [REGEN_HINT])


@pytest.fixture(scope="module")
def suite_files(tmp_path_factory):
    from mace.examples_suite import copy_suite
    dest = tmp_path_factory.mktemp("suite") / "s"
    copy_suite(dest, hydrated=True)
    return dest, sorted(dest.rglob("*.out"))


def test_suite_reader_parity(suite_files):
    root, files = suite_files
    assert len(files) >= 60, len(files)
    t0 = time.time()
    rec = _records(files, root)
    _report("suite", rec, len(files), time.time() - t0)
    if REGEN:
        _save("suite", rec)
        return
    pin = _load_pins().get("suite")
    assert pin, "no suite pins: run once with MACE_REGEN_READER_PARITY=1"
    for c in COMPARISONS:
        assert rec[c]["differ"] == pin[c]["differ"], _differ_message(c, rec[c]["differ"], pin[c]["differ"])
        assert rec[c]["agree"] >= pin[c]["agree"], "%s: %d agree, pinned %d; %s" % (
            c, rec[c]["agree"], pin[c]["agree"], REGEN_HINT)


def test_corpus_reader_parity():
    from helpers import CORPUS
    files = sorted(CORPUS.glob("*/*.out")) if CORPUS.is_dir() else []
    if not files:
        pytest.skip("test/ corpus not present")
    t0 = time.time()
    rec = _records(files, CORPUS)
    n = len(files)
    _report("corpus", rec, n, time.time() - t0)
    assert n >= MIN_CORPUS, n
    if REGEN:
        _save("corpus", rec)
        return
    pin = _load_pins().get("corpus")
    assert pin, "no corpus pins: run once with MACE_REGEN_READER_PARITY=1"
    for c in COMPARISONS:
        now = rec[c]["differ"]
        for fid, pair in pin[c]["differ"].items():
            if (CORPUS / fid).is_file():
                assert now.get(fid) == pair, "%s %s: pinned %s, now %s" % (c, fid, pair, now.get(fid))
        new = sorted(set(now) - set(pin[c]["differ"]))
        if new:
            print("[reader-parity] %s: new disagreements (reported, not failed): %s" % (c, new))


def test_six_numbers_body_equal_to_six():
    """DUPLICATES D24: the two helpers are the same code."""
    from mace.codes.crystal.d3 import seekpath_interface
    from mace.utils import out_convergence

    def body(fn):
        stmts = ast.parse(inspect.getsource(fn).lstrip()).body[0].body
        if stmts and isinstance(stmts[0], ast.Expr) and isinstance(getattr(stmts[0], "value", None), ast.Constant) \
                and isinstance(stmts[0].value.value, str):
            stmts = stmts[1:]
        return [ast.dump(s) for s in stmts]

    assert body(seekpath_interface._six_numbers) == body(out_convergence._six)
