"""The releases QE's and LAMMPS's refusal texts promise (F456-147; Marcus, round 206, question 11: "11c").

This tree ships as MACE 1.2.0 (the 1.2.0 preview; ``mace.__version__`` is "1.2.0" for it too, so the release is
written below as a literal). A text that promises a release at or below the one that ships it promises what that
release does not have. Question 11's option (c), which round 206 chose ("11c"), reads: "Split: "1.2.1" for the QE
calculation types and the LAMMPS ensembles, and keep "1.2.0" for MLIP and xtb, as your third-round promise" (the
third-round sentence: "UFF for now xtb, MLIP, and other FF will be in 1.2.0"). So every caption and every refusal
reason of the two codes names a release later than 1.2.0, except the text of LAMMPS with MLIP, which is pinned by name
(round 330, option (c), moved xtb in LAMMPS to 1.2.1). The texts are built in four places: the captions in
``mace/codes/labels.py``, the sentence ``mace.core.refusal.NOT_YET``, and the ``RELEASE`` values of
``mace/codes/qe/capabilities.py`` and ``mace/codes/lammps/capabilities.py``; the test reads all four.
"""
import re
import shutil

import pytest

from mace.codes import labels
from mace.codes.lammps import capabilities as lcaps
from mace.codes.lammps import schema as lschema
from mace.codes.qe import capabilities as qcaps
from mace.codes.qe import schema as qschema
from mace.core.refusal import NOT_YET

from test_cli_code_qe import DIAMOND_CIF, HBN_CIF, child_env, mace

#: the release this tree ships (the 1.2.0 preview, then 1.2.0)
SHIPS = (1, 2, 0)
#: Marcus, round 206, question 11 "11c": the text that keeps 1.2.0 (the third-round promise for MLIP), in the
#: words of rounds 224 and 227: it arrives in the MACE 1.2.0 full release, not in this preview (round 330, option
#: (c), moved xtb in LAMMPS to 1.2.1)
KEEP_120 = {"RL1": "MLIP support in LAMMPS arrives in the MACE 1.2.0 full release"}
RELEASE_RE = re.compile(r"MACE (\d+)\.(\d+)\.(\d+)")
#: Marcus, rounds 342 (1) and 347: the LAMMPS NVE/NPT/NPH ensembles and QE BAND/DOSS arrive in the 1.2.0 full release
FULL_120 = "the MACE 1.2.0 full release"


def _texts():
    """(where, text) of every caption and refusal reason of QE and LAMMPS, and the schema texts that name a release."""
    out = [("labels.SHORT_REASONS%r" % (k,), v) for k, v in labels.SHORT_REASONS.items() if k[0] in ("qe", "lammps")]
    out += [("qe caps.strings()[%s]" % k, v) for k, v in qcaps.strings().items()]
    out += [("lammps caps.strings()[%s]" % k, v) for k, v in lcaps.strings().items()]
    for code, caps in (("qe", qcaps), ("lammps", lcaps)):
        rec = caps.record("dft" if code == "qe" else "forcefield")
        for axis in ("calc_kinds", "ensembles"):
            for k, v in (getattr(rec, axis, None) or {}).items():
                out.append(("%s record.%s[%s]" % (code, axis, k), v[1] if isinstance(v, tuple) else str(v)))
    out += [("qe schema.SECTION_NOTES[%s]" % k, v) for k, v in qschema.SECTION_NOTES.items()]
    out += [("qe schema._METHOD_TYPE_SHORT[%s]" % k, v) for k, v in qschema._METHOD_TYPE_SHORT.items()]
    for code, sch in (("qe", qschema), ("lammps", lschema)):
        for spec in sch.specs_for_kind(None):
            for field in ("label", "help", "prompt"):
                out.append(("%s spec %s.%s" % (code, spec.key, field), getattr(spec, field, "") or ""))
    return out


def test_no_text_promises_the_release_that_ships_it():
    """Every named release is later than 1.2.0, except the pinned 1.2.0 text (round 206, "11c") and the texts that name
    the 1.2.0 full release, which this preview is not (rounds 342 and 347)."""
    early = []
    for where, text in _texts():
        for m in RELEASE_RE.finditer(text):
            if tuple(int(x) for x in m.groups()) <= SHIPS and text not in KEEP_120.values() and FULL_120 not in text:
                early.append("%s: %r" % (where, text))
    assert early == []


def test_the_split_of_round_206():
    """QE FREQ and xtb in LAMMPS arrive in 1.2.1; QE BAND/DOSS and the LAMMPS NVE/NPT/NPH ensembles in the 1.2.0 full
    release (rounds 342 and 347); MLIP keeps 1.2.0."""
    assert qcaps.RELEASE == "1.2.1" and lcaps.RELEASE == "1.2.1"
    assert qcaps.FULL_RELEASE == "1.2.0" and lcaps.FULL_RELEASE == "1.2.0"
    assert {k: getattr(lcaps, k) for k in KEEP_120} == KEEP_120
    assert lcaps.RL1_XTB == "xtb in LAMMPS arrives in MACE 1.2.1"
    assert NOT_YET == "{what} in {code} arrives in MACE {release}"
    assert qcaps.not_yet("FREQ") == "FREQ in Quantum ESPRESSO arrives in MACE 1.2.1"
    assert labels.SHORT_REASONS[("qe", "calc_type", "FREQ")] == "arrives in MACE " + qcaps.RELEASE
    for kind in ("BAND", "DOSS", "FREQ"):
        assert qcaps.record("dft").calc_kinds[kind] == ("unsupported", qcaps.not_yet(kind))
    for kind in ("BAND", "DOSS"):
        assert qcaps.not_yet(kind) == "%s in Quantum ESPRESSO arrives in the MACE 1.2.0 full release" % kind
        # the caption and the full reason come from the one constant of the code
        assert labels.SHORT_REASONS[("qe", "calc_type", kind)] == "arrives in the MACE %s full release" % qcaps.FULL_RELEASE
    for name, e in (("RL5", "NVE"), ("RL6", "NPT"), ("RL7", "NPH")):
        assert getattr(lcaps, name) == "%s in LAMMPS arrives in the MACE 1.2.0 full release" % e
        assert labels.SHORT_REASONS[("lammps", "ensemble", e.lower())] == "arrives in the MACE %s full release" % lcaps.FULL_RELEASE


def test_the_cli_shows_the_new_texts(tmp_path):
    """Through ``mace_cli``: the LAMMPS ensemble list and its re-ask, and QE's BAND refusal."""
    pytest.importorskip("ase", reason="mace convert reads structures with ASE")
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(HBN_CIF, work / HBN_CIF.name)
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    env = child_env(tmp_path)
    md = mace(env, "convert", "--code", "lammps", "--calc-type", "MD", HBN_CIF.name, cwd=work,
              stdin="\n".join(["", "3", "2", "", "y", "n", ""]))
    assert md.returncode == 0, md.stdout[-3000:] + md.stderr[-3000:]
    assert "  3: NPT (isothermal-isobaric) (not available: arrives in the MACE 1.2.0 full release)" in md.stdout
    assert "NPT in LAMMPS arrives in the MACE 1.2.0 full release" in md.stdout and "arrives in MACE 1.2.0" not in md.stdout
    band = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "BAND", DIAMOND_CIF.name, cwd=work)
    assert band.returncode == 2 and "BAND in Quantum ESPRESSO arrives in the MACE 1.2.0 full release" in band.stderr, band.stderr[-2000:]


# FIX2-P456c row 5 (RF456-R2-8): the docs quote the refusals the code gives (1.2.1 for QE FREQ, "11c", and xtb in
# LAMMPS, round 330; the 1.2.0 full release for MLIP, QE BAND/DOSS and the LAMMPS ensembles, rounds 342 and 347)
DOCS = ("docs/QE.md", "docs/LAMMPS.md", "docs/developer/code_integration.md")
#: also "... arrives in the MACE 1.2.0 full release" (MLIP, rounds 224 and 227)
QUOTED_RE = re.compile(r"([A-Za-z][\w ]*? in (?:QE|Quantum ESPRESSO|LAMMPS) arrives in (?:the )?MACE \d+\.\d+\.\d+(?: full release)?)")


def test_the_docs_quote_the_refusals_the_code_gives():
    from conftest import REPO_ROOT
    product = {m for _, text in _texts() for m in QUOTED_RE.findall(text)}
    product |= {qcaps.not_yet(k) for k in ("BAND", "DOSS", "FREQ")}
    assert {"FREQ in Quantum ESPRESSO arrives in MACE 1.2.1", "NPT in LAMMPS arrives in the MACE 1.2.0 full release"} <= product
    found = []
    for rel in DOCS:
        for line in (REPO_ROOT / rel).read_text().splitlines():
            for quoted in QUOTED_RE.findall(line):
                found.append((rel, quoted.strip()))
    assert len(found) >= 9, found
    wrong = [(rel, q) for rel, q in found if q not in product]
    assert wrong == [], wrong
