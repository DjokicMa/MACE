"""PQ-C: the pw.x input reader, the output reader and the classifier (contracts/QE.md Q4, Q11, Q12;
QE_PARITY §4.1 PQ-C items 1-3).

Every expected number names its source: a fixture line (``tests/data/qe/<id>/<id>.pwo:<line>``), an XML
element of a fixture, an INPUT_PW.def 7.4.1 line (``INPUT_PW:<line>``), a QE 7.4.1 source line, the
PQ-H0 report (``PQ_H0 §n``) or a hand calculation written beside it. The fixtures are read only: every
test copies (and gunzips) them into ``tmp_path``.
"""
import collections
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mace.codes.base import lint_reason
from mace.codes.qe import classify as qc
from mace.codes.qe import read as qr
from mace.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV, HARTREE_TO_J
from mace.core.run import Outcome
from mace.core.units import KBAR_TO_GPA, RY_TO_EV

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "qe"
MANIFEST = json.loads((DATA / "MANIFEST.json").read_text())["fixtures"]

# the Outcome of each Q12 class (contracts/QE.md Q12 "Outcome → DB" column)
CLASS_OUTCOME = {"COMPLETED": "completed", "OPT_CONVERGED": "completed", "OPT_BASIS_DRIFT": "completed",
                 "INPUT_ERROR": "failed", "SCF_NOT_CONVERGED": "failed", "OPT_MAXSTEP": "failed",
                 "PSEUDO_CHANGED": "failed", "DIAG_FAILED": "failed", "OPT_BFGS_FAILED": "failed",
                 "WALLTIME_CLEAN": "stopped", "EXX_NOT_CONVERGED": "failed"}


def stage(fid, tmp_path, *, xml=True):
    """Copy fixture ``fid`` into ``tmp_path/fid`` (``.gz`` files gunzipped) and return its ``.pwo``."""
    dest = tmp_path / fid
    dest.mkdir(parents=True, exist_ok=True)
    for name in MANIFEST[fid]["files"]:
        src = DATA / fid / name
        target = dest / (name[:-3] if name.endswith(".gz") else name)
        if not xml and ".xml" in name:
            continue
        if name.endswith(".gz"):
            with gzip.open(src, "rb") as fin, open(target, "wb") as fout:
                shutil.copyfileobj(fin, fout)
        else:
            shutil.copyfile(src, target)
    return dest / (fid + ".pwo")


def pwi(path, system, cards, *, control="  calculation = 'scf'\n", extra=""):
    """A hand-written pw.x input (the reader takes inputs MACE never wrote: ruling B13 "b")."""
    path.write_text("&CONTROL\n%s/\n&SYSTEM\n%s/\n&ELECTRONS\n/\n%s%s" % (control, system, extra, cards))
    return path


def close(a, b, tol):
    return abs(a - b) <= tol


def vclose(u, v, tol=1e-10):
    return all(abs(x - y) <= tol for x, y in zip(u, v))


def assert_reasons(strings):
    for s in strings:
        assert lint_reason(s) == [], (s, lint_reason(s))


def per_digit(printed_digits):
    """Half a unit of the last printed digit (PQ-C brief §0 row 3: max(1e-8·|x|, this))."""
    return 0.5 * 10.0 ** (-printed_digits)


# ------------------------------------------------------------------------------------- part 1: classes

@pytest.mark.parametrize("fid", sorted(MANIFEST))
def test_classify_every_fixture(fid, tmp_path):
    """MANIFEST.json ``classes[0]`` for every PQ-H0 fixture (contracts/QE.md Q12; PQ_H0 §5)."""
    out = stage(fid, tmp_path)
    expected = MANIFEST[fid]["classes"][0]
    assert qc.classify(out) == (CLASS_OUTCOME[expected], expected)
    facts = qr.facts(out)
    assert facts.outcome == Outcome(CLASS_OUTCOME[expected])
    assert facts.error_class == expected


def test_manifest_class_counts():
    # counted by script from MANIFEST.json classes[0] (PQ-C brief §0 row 1 and §8 table); PQ-B2c appended one row,
    # F28_exx_maxstep (EXX_NOT_CONVERGED, contracts/QE.md Q12 :387)
    # FIX-W17b appended F29_scan_sp_stress (INPUT_ERROR, PQ-B2c's d_si_scan_sp, REV-W17 finding 2)
    counts = collections.Counter(v["classes"][0] for v in MANIFEST.values())
    assert counts == {"COMPLETED": 20, "INPUT_ERROR": 11, "SCF_NOT_CONVERGED": 5, "OPT_CONVERGED": 4,
                      "OPT_MAXSTEP": 3, "WALLTIME_CLEAN": 2, "PSEUDO_CHANGED": 1, "EXX_NOT_CONVERGED": 1}
    assert len(MANIFEST) == 47


def test_spin_polarized_meta_gga_stress_stop_is_input_error(tmp_path):
    # F29_scan_sp_stress.pwo:328-329 "     Error in routine stres_gradcorr (1):" / "     Meta-GGA stress does not work
    # with spin polarization" (stres_gradcorr.f90:54-55@qe-7.4.1: meta functional and nspin > 1, the stress on);
    # its SCF converged first (:298 "!    total energy", :312 "convergence has been achieved") and no "JOB DONE."
    out = stage("F29_scan_sp_stress", tmp_path)
    text = out.read_text()
    assert "Meta-GGA stress does not work with spin polarization" in text and "JOB DONE." not in text
    assert qc.SCF_CONVERGED_RE.search(text)
    assert qc.classify(out) == ("failed", "INPUT_ERROR")
    facts = qr.facts(out)
    assert facts.error_class == "INPUT_ERROR" and facts.raw["error_routine"] == "stres_gradcorr"
    # the fixture is the whole real output (<= 64 KiB) and holds no pseudopotential content
    meta = MANIFEST["F29_scan_sp_stress"]["files"]["F29_scan_sp_stress.pwo"]
    assert out.stat().st_size == meta["bytes"] == meta["original"]["bytes"] <= 64 * 1024
    assert "<PP_" not in text and "<UPF" not in text


def test_exx_line_is_not_scf_not_converged(tmp_path):
    # electrons.f90:374 prints "     EXX convergence NOT achieved after <n> iterations: stopping" (PQ_H0 §13
    # F19 table, row 377); the SCF row is anchored ^\s+convergence NOT achieved after (electrons.f90:1226)
    exx = "     EXX convergence NOT achieved after   3 iterations: stopping"
    assert qc.SCF_NOT_CONVERGED_RE.search(exx) is None
    out = stage("F13a_scf_maxstep", tmp_path)
    text = out.read_text()
    # F13a_scf_maxstep.pwo:170 "     convergence NOT achieved after   3 iterations: stopping"
    line = "     convergence NOT achieved after   3 iterations: stopping"
    assert line in text
    out.write_text(text.replace(line, exx))
    assert qc.classify(out)[1] != "SCF_NOT_CONVERGED"


def test_hybrid_without_double_bang_is_not_completed(tmp_path):
    # F06a_diamond_hse06_k4.pwo:473 holds the "!!" line and :479 "EXX self-consistency reached"; without
    # them the run is a hybrid that never finished its EXX loop, so it is not COMPLETED (brief §1.2 row 11)
    out = stage("F06a_diamond_hse06_k4", tmp_path)
    lines = [l for l in out.read_text().splitlines(True)
             if not l.startswith("!!") and "EXX self-consistency reached" not in l]
    out.write_text("".join(lines))
    assert qc.classify(out) == ("unknown", None)


def _exx_stop_then_converged_relax(tmp_path):
    """F28's first step (its EXX loop stopped at exx_maxstep = 1, F28_exx_maxstep.pwo:381) followed by a step
    whose EXX loop converges and a converged BFGS: F07's second step from its "BFGS Geometry Optimization" header
    through its "!!" line and "EXX self-consistency reached" (F07_diamond_hse06_vcrelax.pwo:1543-2233), then
    F04's end of a converged relax ("bfgs converged in", F04_diamond_relax.pwo:518 to its "JOB DONE." :583).
    At exx_maxstep pw.x sets conv_elec and the relax goes on (electrons.f90:342-346@qe-7.4.1)."""
    f28 = stage("F28_exx_maxstep", tmp_path).read_text().splitlines(True)
    f07 = stage("F07_diamond_hse06_vcrelax", tmp_path).read_text().splitlines(True)
    f04 = stage("F04_diamond_relax", tmp_path).read_text().splitlines(True)
    head = f28[:next(i for i, l in enumerate(f28) if "Writing all to output data dir" in l)]
    start = next(i for i, l in enumerate(f07) if l.startswith("     BFGS Geometry Optimization"))
    stop = next(i for i, l in enumerate(f07) if i > start and "EXX self-consistency reached" in l)
    tail = f04[next(i for i, l in enumerate(f04) if "bfgs converged in" in l):]
    return head, f07[start:stop + 1], tail


def test_exx_stop_followed_by_a_converged_step_is_not_exx_not_converged(tmp_path):
    # REV-W17 finding 15: row 4 only when no converged EXX loop follows the last stop line
    head, step, tail = _exx_stop_then_converged_relax(tmp_path)
    assert any(qc.EXX_NOT_CONVERGED_RE.search(l) for l in head)
    out = tmp_path / "relax.pwo"
    out.write_text("".join(head + step + tail))
    assert qc.classify(out) == ("completed", "OPT_CONVERGED")
    # the same relax without the later step's "!!" and "EXX self-consistency reached" lines stays row 4
    out.write_text("".join(head + [l for l in step if not l.startswith("!!")
                                   and "EXX self-consistency reached" not in l] + tail))
    assert qc.classify(out) == ("failed", "EXX_NOT_CONVERGED")
    # a stop line after the converged step is the last one: row 4 again
    stop_line = next(l for l in head if qc.EXX_NOT_CONVERGED_RE.search(l))
    out.write_text("".join(head + step + [stop_line] + tail))
    assert qc.classify(out) == ("failed", "EXX_NOT_CONVERGED")
    # F28 itself is unchanged (MANIFEST classes[0])
    assert qc.classify(stage("F28_exx_maxstep", tmp_path)) == ("failed", "EXX_NOT_CONVERGED")


def test_input_error_records_other_routines(tmp_path):
    # an errore banner from a routine outside the input set is not INPUT_ERROR; raw["error_routine"] keeps it
    out = tmp_path / "x.pwo"
    out.write_text("\n     Program PWSCF v.7.4.1 starts on 30Oct2026 at 14:42:34 \n"
                   "     Error in routine c_bands (1):\n     something else\n")
    assert qc.classify(out) == ("unknown", None)
    assert qr.facts(out).raw["error_routine"] == "c_bands"


def test_source_only_rows(tmp_path):
    # the strings of PQ_H0 §13 F19 (no fixture): LAXlib/cdiaghg.f90:521, :167, c_bands.f90:329,
    # bfgs_module.f90:1110, :473
    for text, cls in (("     problems computing cholesky\n", "DIAG_FAILED"),
                      ("     S matrix not positive definite\n", "DIAG_FAILED"),
                      ("     too many bands are not converged\n", "DIAG_FAILED"),
                      ("     bfgs failed after  12 scf cycles and  10 bfgs steps\n", "OPT_BFGS_FAILED"),
                      ("     history already reset at previous step: stopping\n", "OPT_BFGS_FAILED")):
        out = tmp_path / "s.pwo"
        out.write_text(text + "   JOB DONE.\n")
        assert qc.classify(out) == ("failed", cls)


# ----------------------------------------------------------------------------------- part 2: exit_status

def _xml_with_exit_status(src_xml, dest_xml, status):
    text = src_xml.read_text()
    new, n = re.subn(r"<exit_status>\d+</exit_status>", "<exit_status>%d</exit_status>" % status, text)
    assert n == 1
    dest_xml.write_text(new)


def test_exit_status(tmp_path):
    # mapping: 0 done, 2 SCF not converged, 3 max steps, 255 user stop/max CPU (run_pwscf.f90:103-347,
    # PQ_H0 §13 item 6); F13a's XML holds <exit_status>2 (PQ_H0 §5 F13a)
    out = stage("F03_diamond_pbe_scf", tmp_path)
    _xml_with_exit_status(out.with_suffix(".xml"), out.with_suffix(".xml"), 2)
    facts = qr.facts(out)
    assert facts.error_class == "COMPLETED"                     # stdout wins (contracts/QE.md Q12 E5 note)
    assert facts.raw["exit_status"] == 2
    assert dict(facts.raw["exit_status_mismatch"]) == {"stdout_class": "COMPLETED", "exit_status": 2}

    f23 = stage("F23_si_pbe_scf_fixed", tmp_path)
    out = stage("F13a_scf_maxstep", tmp_path)
    _xml_with_exit_status(f23.with_suffix(".xml"), out.with_suffix(".xml"), 2)
    facts = qr.facts(out)
    assert facts.error_class == "SCF_NOT_CONVERGED"
    assert facts.raw["exit_status"] == 2
    assert facts.raw.get("exit_status_mismatch") is None

    # every one of the 8 XML fixtures holds <exit_status>0 (PQ-C brief §0 row 2) and agrees with its class
    for fid in ("F03_diamond_pbe_scf", "F04_diamond_relax", "F05_diamond_vcrelax", "F08a_hbn_relax_2d",
                "F08b_hbn_vcrelax_2dxy", "F10_fe_bcc_fm", "F11_nio_afm_741", "F23_si_pbe_scf_fixed"):
        facts = qr.facts(stage(fid, tmp_path / "all"))
        assert facts.raw["exit_status"] == 0 and facts.raw.get("exit_status_mismatch") is None, fid


# ------------------------------------------------------------------------------------- part 3: ibrav

CD1 = 7.0                       # celldm(1) in bohr
A0 = CD1 * BOHR_TO_ANGSTROM     # alat = celldm(1) (INPUT_PW:570-571), in Å
BA, CA = 1.3, 1.7               # celldm(2) = b/a, celldm(3) = c/a
COSBC, COSAC, COSAB = 0.21, -0.17, 0.33     # cos(alpha), cos(beta), cos(gamma)
# the A-form (Å): INPUT_PW:568-570 "EITHER celldm OR A, B, C, cosAB, cosAC, cosBC but NOT both"
AA, AB, AC = 3.1, 4.03, 5.27


def inputpw_vectors(ibrav, a, b, c, ca, cb, cg):
    """The INPUT_PW.def 7.4.1 formulas (ca = cos(bc), cb = cos(ac), cg = cos(ab)), quoted line by line."""
    s3 = math.sqrt(3.0)
    if ibrav == 1:      # :592 v1 = a(1,0,0), v2 = a(0,1,0), v3 = a(0,0,1)
        return [[a, 0, 0], [0, a, 0], [0, 0, a]]
    if ibrav == 2:      # :595 v1 = (a/2)(-1,0,1), v2 = (a/2)(0,1,1), v3 = (a/2)(-1,1,0)
        return [[-a / 2, 0, a / 2], [0, a / 2, a / 2], [-a / 2, a / 2, 0]]
    if ibrav == 3:      # :598 v1 = (a/2)(1,1,1), v2 = (a/2)(-1,1,1), v3 = (a/2)(-1,-1,1)
        return [[a / 2, a / 2, a / 2], [-a / 2, a / 2, a / 2], [-a / 2, -a / 2, a / 2]]
    if ibrav == -3:     # :600 v1 = (a/2)(-1,1,1), v2 = (a/2)(1,-1,1), v3 = (a/2)(1,1,-1)
        return [[-a / 2, a / 2, a / 2], [a / 2, -a / 2, a / 2], [a / 2, a / 2, -a / 2]]
    if ibrav == 4:      # :603 v1 = a(1,0,0), v2 = a(-1/2,sqrt(3)/2,0), v3 = a(0,0,c/a)
        return [[a, 0, 0], [-a / 2, a * s3 / 2, 0], [0, 0, c]]
    if ibrav in (5, -5):
        # :611 tx=sqrt((1-c)/2), ty=sqrt((1-c)/6), tz=sqrt((1+2c)/3), c = celldm(4) = cos(gamma)
        tx, ty, tz = math.sqrt((1 - cg) / 2), math.sqrt((1 - cg) / 6), math.sqrt((1 + 2 * cg) / 3)
        if ibrav == 5:  # :608 v1 = a(tx,-ty,tz), v2 = a(0,2ty,tz), v3 = a(-tx,-ty,tz)
            return [[a * tx, -a * ty, a * tz], [0, 2 * a * ty, a * tz], [-a * tx, -a * ty, a * tz]]
        # :613-617 a' = a/sqrt(3); v1 = a'(u,v,v), v2 = a'(v,u,v), v3 = a'(v,v,u);
        #          u = tz - 2*sqrt(2)*ty, v = tz + sqrt(2)*ty
        u, v, ap = tz - 2 * math.sqrt(2) * ty, tz + math.sqrt(2) * ty, a / s3
        return [[ap * u, ap * v, ap * v], [ap * v, ap * u, ap * v], [ap * v, ap * v, ap * u]]
    if ibrav == 6:      # :624 v1 = a(1,0,0), v2 = a(0,1,0), v3 = a(0,0,c/a)
        return [[a, 0, 0], [0, a, 0], [0, 0, c]]
    if ibrav == 7:      # :627 v1=(a/2)(1,-1,c/a), v2=(a/2)(1,1,c/a), v3=(a/2)(-1,-1,c/a)
        return [[a / 2, -a / 2, c / 2], [a / 2, a / 2, c / 2], [-a / 2, -a / 2, c / 2]]
    if ibrav == 8:      # :631 v1 = (a,0,0), v2 = (0,b,0), v3 = (0,0,c)
        return [[a, 0, 0], [0, b, 0], [0, 0, c]]
    if ibrav == 9:      # :635 v1 = (a/2, b/2,0), v2 = (-a/2,b/2,0), v3 = (0,0,c)
        return [[a / 2, b / 2, 0], [-a / 2, b / 2, 0], [0, 0, c]]
    if ibrav == -9:     # :637 v1 = (a/2,-b/2,0), v2 = (a/2, b/2,0), v3 = (0,0,c)
        return [[a / 2, -b / 2, 0], [a / 2, b / 2, 0], [0, 0, c]]
    if ibrav == 91:     # :641 v1 = (a, 0, 0), v2 = (0,b/2,-c/2), v3 = (0,b/2,c/2)
        return [[a, 0, 0], [0, b / 2, -c / 2], [0, b / 2, c / 2]]
    if ibrav == 10:     # :645 v1 = (a/2,0,c/2), v2 = (a/2,b/2,0), v3 = (0,b/2,c/2)
        return [[a / 2, 0, c / 2], [a / 2, b / 2, 0], [0, b / 2, c / 2]]
    if ibrav == 11:     # :649 v1=(a/2,b/2,c/2), v2=(-a/2,b/2,c/2), v3=(-a/2,-b/2,c/2)
        return [[a / 2, b / 2, c / 2], [-a / 2, b / 2, c / 2], [-a / 2, -b / 2, c / 2]]
    if ibrav == 12:     # :654 v1=(a,0,0), v2=(b*cos(gamma),b*sin(gamma),0), v3 = (0,0,c)
        return [[a, 0, 0], [b * cg, b * math.sqrt(1 - cg * cg), 0], [0, 0, c]]
    if ibrav == -12:    # :659 v1 = (a,0,0), v2 = (0,b,0), v3 = (c*cos(beta),0,c*sin(beta))
        return [[a, 0, 0], [0, b, 0], [c * cb, 0, c * math.sqrt(1 - cb * cb)]]
    if ibrav == 13:     # :665-667 v1 = (a/2,0,-c/2), v2 = (b*cos(gamma), b*sin(gamma), 0), v3 = (a/2,0,c/2)
        return [[a / 2, 0, -c / 2], [b * cg, b * math.sqrt(1 - cg * cg), 0], [a / 2, 0, c / 2]]
    if ibrav == -13:    # :673-675 v1 = (a/2,b/2,0), v2 = (-a/2,b/2,0), v3 = (c*cos(beta),0,c*sin(beta))
        return [[a / 2, b / 2, 0], [-a / 2, b / 2, 0], [c * cb, 0, c * math.sqrt(1 - cb * cb)]]
    if ibrav == 14:     # :685-689 v1 = (a,0,0), v2 = (b*cos(gamma), b*sin(gamma), 0),
        # v3 = (c*cos(beta), c*(cos(alpha)-cos(beta)cos(gamma))/sin(gamma),
        #       c*sqrt(1 + 2*cos(alpha)cos(beta)cos(gamma) - cos(alpha)^2-cos(beta)^2-cos(gamma)^2)/sin(gamma))
        sg = math.sqrt(1 - cg * cg)
        return [[a, 0, 0], [b * cg, b * sg, 0],
                [c * cb, c * (ca - cb * cg) / sg, c * math.sqrt(1 + 2 * ca * cb * cg - ca * ca - cb * cb - cg * cg) / sg]]
    raise AssertionError(ibrav)


def _dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def _norm(u):
    return math.sqrt(_dot(u, u))


def _cos(u, v):
    return _dot(u, v) / (_norm(u) * _norm(v))


def _vol(m):
    a, b, c = m
    return abs(a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]))


def invariants(ibrav, a, b, c, ca, cb, cg):
    """Hand formulas, independent of the vector formulas: (|v1|, |v2|, |v3|) or None, volume, cosines."""
    s3 = math.sqrt(3.0)
    tri = math.sqrt(1 + 2 * ca * cb * cg - ca * ca - cb * cb - cg * cg)
    return {
        1: ((a, a, a), a ** 3, (0, 0, 0)),
        2: ((a / math.sqrt(2),) * 3, a ** 3 / 4, (0.5, 0.5, 0.5)),             # fcc: angles 60°
        3: ((a * s3 / 2,) * 3, a ** 3 / 2, None),
        -3: ((a * s3 / 2,) * 3, a ** 3 / 2, None),
        4: ((a, a, c), s3 / 2 * a * a * c, (-0.5, 0, 0)),                       # gamma = 120°
        5: ((a, a, a), a ** 3 * math.sqrt(1 - 3 * cg ** 2 + 2 * cg ** 3), (cg, cg, cg)),
        -5: ((a, a, a), a ** 3 * math.sqrt(1 - 3 * cg ** 2 + 2 * cg ** 3), (cg, cg, cg)),
        6: ((a, a, c), a * a * c, (0, 0, 0)),
        7: (None, a * a * c / 2, None),
        8: ((a, b, c), a * b * c, (0, 0, 0)),
        9: (None, a * b * c / 2, None),
        -9: (None, a * b * c / 2, None),
        91: (None, a * b * c / 2, None),
        10: (None, a * b * c / 4, None),
        11: (None, a * b * c / 2, None),
        12: ((a, b, c), a * b * c * math.sqrt(1 - cg * cg), (cg, 0, 0)),
        -12: ((a, b, c), a * b * c * math.sqrt(1 - cb * cb), (0, cb, 0)),
        13: (None, a * b * c * math.sqrt(1 - cg * cg) / 2, None),
        -13: (None, a * b * c * math.sqrt(1 - cb * cb) / 2, None),
        14: ((a, b, c), a * b * c * tri, (cg, cb, ca)),
    }[ibrav]


IBRAVS = (1, 2, 3, -3, 4, 5, -5, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14)
A_FORM = (5, -5, 12, -12, 13, -13, 14)
CARDS_ONE_ATOM = "ATOMIC_SPECIES\n  C 12.011 C_std.upf\nATOMIC_POSITIONS crystal\n  C 0 0 0\nK_POINTS gamma\n"


def _celldm_system(ibrav):
    lines = ["  ibrav = %d" % ibrav, "  celldm(1) = %r" % CD1, "  nat = 1", "  ntyp = 1", "  ecutwfc = 30"]
    lines += ["  celldm(2) = %r" % BA, "  celldm(3) = %r" % CA]
    # cosine slots (INPUT_PW table; latgen.f90:653-673 abc2celldm): 5, -5, 12, 13 -> celldm(4) = cos(ab);
    # -12, -13 -> celldm(5) = cos(ac); 14 -> (4) = cos(bc), (5) = cos(ac), (6) = cos(ab)
    if ibrav in (5, -5, 12, 13):
        lines.append("  celldm(4) = %r" % COSAB)
    if ibrav in (-12, -13):
        lines.append("  celldm(5) = %r" % COSAC)
    if ibrav == 14:
        lines += ["  celldm(4) = %r" % COSBC, "  celldm(5) = %r" % COSAC, "  celldm(6) = %r" % COSAB]
    return "\n".join(lines) + "\n"


def _check_cell(cell, ibrav, a, b, c):
    expected = inputpw_vectors(ibrav, a, b, c, COSBC, COSAC, COSAB)
    for got, want in zip(cell, expected):
        assert vclose(got, want, 1e-10), (ibrav, got, want)
    lengths, volume, cosines = invariants(ibrav, a, b, c, COSBC, COSAC, COSAB)
    assert close(_vol(cell), volume, 1e-10), (ibrav, _vol(cell), volume)
    if lengths is not None:
        assert vclose([_norm(v) for v in cell], lengths, 1e-10), ibrav
    if cosines is not None:
        got = (_cos(cell[0], cell[1]), _cos(cell[0], cell[2]), _cos(cell[1], cell[2]))
        assert vclose(got, cosines, 1e-10), (ibrav, got, cosines)


@pytest.mark.parametrize("ibrav", IBRAVS)
def test_ibrav_every_value(ibrav, tmp_path):
    inp = pwi(tmp_path / "c.pwi", _celldm_system(ibrav), CARDS_ONE_ATOM)
    parsed = qr.parse_input(inp)
    assert parsed.refusal is None, parsed.refusal
    _check_cell(parsed.cell_A, ibrav, A0, A0 * BA, A0 * CA)
    if ibrav in A_FORM:
        system = ["  ibrav = %d" % ibrav, "  A = %r" % AA, "  B = %r" % AB, "  C = %r" % AC,
                  "  cosAB = %r" % COSAB, "  cosAC = %r" % COSAC, "  cosBC = %r" % COSBC,
                  "  nat = 1", "  ntyp = 1", "  ecutwfc = 30"]
        parsed = qr.parse_input(pwi(tmp_path / "a.pwi", "\n".join(system) + "\n", CARDS_ONE_ATOM))
        assert parsed.refusal is None, parsed.refusal
        _check_cell(parsed.cell_A, ibrav, AA, AB, AC)
    if ibrav == -13:
        # INPUT_PW:677-678 "until QE v.6.4.1, axis for ibrav=-13 had a different definition"
        assert any("ibrav=-13" in n for n in parsed.notes)
    assert_reasons(parsed.notes)
    # the crystal position (0, 0, 0) is the origin; input_structure carries the cell (3D: pbc from the default)
    s = qr.input_structure(inp)
    assert s.pbc == (True, True, True) and s.numbers == (6,)


def test_ibrav_refusals(tmp_path):
    both = _celldm_system(4) + "  A = 3.1\n"
    p = qr.parse_input(pwi(tmp_path / "b.pwi", both, CARDS_ONE_ATOM))
    # INPUT_PW:568-570 "but NOT both"
    assert p.refusal == "give either celldm or A, B, C, cosAB, cosAC, cosBC, not both"
    with pytest.raises(qr.QEInputError):
        qr.input_structure(tmp_path / "b.pwi")
    bad = qr.parse_input(pwi(tmp_path / "u.pwi", "  ibrav = 15\n  celldm(1) = 7.0\n  nat = 1\n  ntyp = 1\n",
                             CARDS_ONE_ATOM))
    assert bad.refusal and "15" in bad.refusal                  # latgen.f90 "nonexistent bravais lattice"
    none = qr.parse_input(pwi(tmp_path / "n.pwi", "  ibrav = 2\n  nat = 1\n  ntyp = 1\n", CARDS_ONE_ATOM))
    assert none.refusal and "celldm(1)" in none.refusal
    cp = qr.parse_input(pwi(tmp_path / "p.pwi", "  ibrav = 2\n  celldm(1) = 7.0\n  nat = 1\n  ntyp = 1\n",
                            CARDS_ONE_ATOM + "CELL_PARAMETERS bohr\n 1 0 0\n 0 1 0\n 0 0 1\n"))
    # INPUT_PW:3983 CELL_PARAMETERS "must be present if ibrav == 0, must be absent otherwise"
    assert cp.refusal and "CELL_PARAMETERS" in cp.refusal
    assert_reasons([p.refusal, bad.refusal, none.refusal, cp.refusal])


def test_ibrav_ase_cross_check(tmp_path):
    espresso = pytest.importorskip("ase.io.espresso")
    fn = getattr(espresso, "ibrav_to_cell", None)
    if fn is None:
        pytest.skip("this ASE has no ibrav_to_cell (removed after 3.22.1)")
    # ASE 3.22.1 implements every value but 91 and -13, and its 11 row raises (PQ-C brief §0 row 11)
    for ibrav in (1, 2, 3, -3, 4, 5, -5, 6, 7, 8, 9, -9, 10, 12, -12, 13, 14):
        system = {"ibrav": ibrav, "a": AA, "b": AB, "c": AC, "cosab": COSAB, "cosac": COSAC, "cosbc": COSBC}
        _, cell = fn(system)
        lines = ["  ibrav = %d" % ibrav, "  A = %r" % AA, "  B = %r" % AB, "  C = %r" % AC,
                 "  cosAB = %r" % COSAB, "  cosAC = %r" % COSAC, "  cosBC = %r" % COSBC, "  nat = 1", "  ntyp = 1"]
        parsed = qr.parse_input(pwi(tmp_path / ("x%d.pwi" % ibrav), "\n".join(lines) + "\n", CARDS_ONE_ATOM))
        for got, want in zip(parsed.cell_A, [list(map(float, r)) for r in cell]):
            assert vclose(got, want, 1e-10), ibrav


# ------------------------------------------------------------------------------- part 4: cards, algebra

F27_CELL = ((0.0, 2.7155, 2.7155), (2.7155, 0.0, 2.7155), (2.7155, 2.7155, 0.0))   # F27 .pwi CELL_PARAMETERS
F27_SI2 = (1.35775, 1.35775, 1.35775)       # hand: 0.25 * (v1 + v2 + v3) of F27's cell, Å
SPECIES_SI = "ATOMIC_SPECIES\n  Si 28.085 Si_std.upf\n"
KGAMMA = "K_POINTS gamma\n"
SYS_SI = "  ibrav = 0\n  nat = 2\n  ntyp = 1\n  ecutwfc = 36\n"


def _cell_card(header, scale):
    return header + "\n" + "".join("  %r %r %r\n" % tuple(x * scale for x in r) for r in F27_CELL)


def test_cards_and_algebra(tmp_path):
    pos = "ATOMIC_POSITIONS crystal\n  Si 0 0 0\n  Si 0.25 0.25 0.25\n"
    b = 1.0 / BOHR_TO_ANGSTROM
    cases = [  # (system addition, cell card); INPUT_PW:3962-3979, cell_base.f90 cell_base_init
        ("", _cell_card("CELL_PARAMETERS angstrom", 1.0)),
        ("", _cell_card("CELL_PARAMETERS {angstrom}", 1.0)),
        ("", _cell_card("CELL_PARAMETERS (angstrom)", 1.0)),
        ("", _cell_card("CELL_PARAMETERS bohr", b)),
        ("  A = 5.431\n", _cell_card("CELL_PARAMETERS alat", 1 / 5.431)),             # 2.7155 = 5.431 / 2
        ("  celldm(1) = %r\n" % (5.431 * b), _cell_card("CELL_PARAMETERS alat", 1 / 5.431)),
        ("  A = 5.431\n", _cell_card("CELL_PARAMETERS", 1 / 5.431)),                  # deprecated: alat
        ("", _cell_card("CELL_PARAMETERS", b)),                                        # deprecated: bohr
    ]
    for i, (sysadd, card) in enumerate(cases):
        p = qr.parse_input(pwi(tmp_path / ("c%d.pwi" % i), SYS_SI + sysadd, SPECIES_SI + card + pos + KGAMMA))
        assert p.refusal is None, (i, p.refusal)
        for got, want in zip(p.cell_A, F27_CELL):
            assert vclose(got, want, 1e-12), (i, got)
        assert vclose(p.positions_A[1], F27_SI2, 1e-12), i
        if card.splitlines()[0].strip() == "CELL_PARAMETERS":
            assert any("deprecated" in n for n in p.notes), i
        assert_reasons(p.notes)
    # bohr/angstrom with a lattice parameter: cell_base.f90 "lattice parameter specified twice"
    p = qr.parse_input(pwi(tmp_path / "tw.pwi", SYS_SI + "  A = 5.431\n",
                           SPECIES_SI + _cell_card("CELL_PARAMETERS angstrom", 1.0) + pos + KGAMMA))
    assert p.refusal and "twice" in p.refusal

    # ATOMIC_POSITIONS alat / bohr / angstrom / crystal (INPUT_PW:3643-3653) give the same F27 positions
    cell = _cell_card("CELL_PARAMETERS alat", 1 / 5.431)
    for unit, scale in (("alat", 1 / 5.431), ("bohr", b), ("angstrom", 1.0), ("", 1 / 5.431)):
        card = "ATOMIC_POSITIONS %s\n  Si 0 0 0\n  Si %r %r %r\n" % ((unit,) + tuple(x * scale for x in F27_SI2))
        p = qr.parse_input(pwi(tmp_path / ("p%s.pwi" % unit), SYS_SI + "  A = 5.431\n", SPECIES_SI + cell + card + KGAMMA))
        assert p.refusal is None, (unit, p.refusal)
        assert vclose(p.positions_A[1], F27_SI2, 1e-12), unit
        if not unit:
            assert any("deprecated" in n for n in p.notes)

    # INPUT_PW:3707-3722 algebra: "C  1/3   1/2*3^(-1/2)   0" is "C  0.333333  0.288675  0.000000"
    alg = "ATOMIC_POSITIONS crystal\n  Si 0 0 0\n  Si 1/3 1/2*3^(-1/2) 0 0 0 1\n"
    p = qr.parse_input(pwi(tmp_path / "alg.pwi", SYS_SI, SPECIES_SI + _cell_card("CELL_PARAMETERS angstrom", 1.0)
                           + alg + KGAMMA))
    assert p.refusal is None, p.refusal
    frac = (1 / 3, 0.5 / math.sqrt(3), 0.0)          # 0.288675134594813 = 1/(2*sqrt(3))
    want = [sum(frac[k] * F27_CELL[k][j] for k in range(3)) for j in range(3)]
    assert vclose(p.positions_A[1], want, 1e-12)
    assert p.if_pos == ((1, 1, 1), (0, 0, 1))           # optional if_pos columns (INPUT_PW ATOMIC_POSITIONS)
    assert qr.evaluate("1/2") == 0.5 and close(qr.evaluate("3^(-1/2)"), 1 / math.sqrt(3), 1e-15)
    assert qr.evaluate("-0.25") == -0.25 and qr.evaluate("2*(1+1)/8") == 0.5
    for token in ("+0.5", "sin(1)", "__import__('os')", "1/0", "0.5.5"):
        bad = qr.parse_input(pwi(tmp_path / "bad.pwi", SYS_SI, SPECIES_SI + _cell_card("CELL_PARAMETERS angstrom", 1.0)
                                 + "ATOMIC_POSITIONS crystal\n  Si 0 0 0\n  Si %s 0 0\n" % token + KGAMMA))
        assert bad.refusal is not None, token
        assert_reasons([bad.refusal])
    sg = qr.parse_input(pwi(tmp_path / "sg.pwi", SYS_SI, SPECIES_SI + _cell_card("CELL_PARAMETERS angstrom", 1.0)
                            + "ATOMIC_POSITIONS crystal_sg\n  Si 8a\n" + KGAMMA))
    assert sg.refusal == "Wyckoff-position input (crystal_sg) is not read yet: give every atom"

    # stdout card headers (F24_polyacetylene_vc_x.pwo:474 "CELL_PARAMETERS (angstrom)", :479
    # "ATOMIC_POSITIONS (crystal)"; vc-relax with an alat cell prints "CELL_PARAMETERS (alat= ...)")
    assert qr.parse_card_header("CELL_PARAMETERS (angstrom)") == ("CELL_PARAMETERS", "angstrom", None)
    assert qr.parse_card_header("CELL_PARAMETERS (alat= 4.6474)") == ("CELL_PARAMETERS", "alat", 4.6474)
    assert qr.parse_card_header("ATOMIC_POSITIONS {crystal}") == ("ATOMIC_POSITIONS", "crystal", None)
    assert qr.parse_card_header("K_POINTS automatic") == ("K_POINTS", "automatic", None)
    assert qr.parse_card_header("CELL_PARAMETERS") == ("CELL_PARAMETERS", "", None)


def test_namelists_and_labels(tmp_path):
    text = ("&control\n calculation='relax', prefix = \"si\" ! a comment\n tprnfor=.TRUE., tstress = T\n/\n"
            "&System\n ibrav=0, nat=3, ntyp=2, ecutwfc=3.6d1\n starting_magnetization(2) = 0.5\n"
            " celldm(1) = 10.0, 1.0, 2.0\n/\n&electrons\n conv_thr=1.0D-8\n/\n&IONS\n/\n"
            "ATOMIC_SPECIES\n Fe1 55.845 Fe.upf\n C_h 12.011 C.upf\n"
            "CELL_PARAMETERS alat\n 1 0 0\n 0 1 0\n 0 0 1\n"
            "ATOMIC_POSITIONS crystal\n Fe1 0 0 0\n C_h 0.5 0.5 0.5\n Fe1 0.5 0 0\n"
            "K_POINTS automatic\n 2 2 2 1 1 1\n")
    inp = tmp_path / "n.pwi"
    inp.write_text(text)
    p = qr.parse_input(inp)
    assert p.refusal is None, p.refusal
    nl = p.namelists
    assert nl["control"]["calculation"] == "relax" and nl["control"]["prefix"] == "si"
    assert nl["control"]["tprnfor"] is True and nl["control"]["tstress"] is True
    assert nl["system"]["ecutwfc"] == 36.0 and nl["electrons"]["conv_thr"] == 1e-8
    assert nl["system"]["starting_magnetization(2)"] == 0.5
    # Fortran namelist semantics: "celldm(1) = 10.0, 1.0, 2.0" fills celldm(1..3)
    assert (nl["system"]["celldm(1)"], nl["system"]["celldm(2)"], nl["system"]["celldm(3)"]) == (10.0, 1.0, 2.0)
    assert p.labels == ("Fe1", "C_h", "Fe1")
    s = qr.input_structure(inp)
    assert s.numbers == (26, 6, 26) and s.labels == ("Fe1", "C_h", "Fe1")
    assert p.kpoints.kind == "automatic" and p.kpoints.grid == (2, 2, 2) and p.kpoints.shift == (1, 1, 1)
    # labels: "Ni2" -> Ni, an X dummy atom and an unknown symbol are refused
    for label, ok in (("Ni2", True), ("X", False), ("Qq", False)):
        t = text.replace("C_h", label)
        (tmp_path / "l.pwi").write_text(t)
        q = qr.parse_input(tmp_path / "l.pwi")
        assert (q.refusal is None) is ok, (label, q.refusal)


# ------------------------------------------------------------------------------------ part 5: K_POINTS

def test_kpoints_every_form(tmp_path):
    for fid, grid in (("F03_diamond_pbe_scf", (12, 12, 12)), ("F08b_hbn_vcrelax_2dxy", (16, 16, 1))):
        # F03_diamond_pbe_scf.pwi:36 "12 12 12 0 0 0"; F08b_hbn_vcrelax_2dxy.pwi:51 "16 16 1 0 0 0"
        inp = stage(fid, tmp_path).with_suffix(".pwi")
        p = qr.parse_input(inp)
        assert p.kpoints.kind == "automatic" and p.kpoints.grid == grid and p.kpoints.shift == (0, 0, 0)
        km = qr.kmesh_of(inp)
        assert km.grid == grid and km.shift == (0, 0, 0) and km.rule == "qe:automatic"
    # F08b: assume_isolated = '2D' -> pbc (T, T, F) (INPUT_PW:1597; brief §1.4)
    assert qr.kmesh_of(tmp_path / "F08b_hbn_vcrelax_2dxy" / "F08b_hbn_vcrelax_2dxy.pwi").pbc == (True, True, False)

    base = SPECIES_SI + _cell_card("CELL_PARAMETERS angstrom", 1.0) + "ATOMIC_POSITIONS crystal\n Si 0 0 0\n Si 0.25 0.25 0.25\n"
    g = pwi(tmp_path / "g.pwi", SYS_SI, base + "K_POINTS gamma\n")
    assert qr.parse_input(g).kpoints.grid == (1, 1, 1)
    km = qr.kmesh_of(g)
    assert km.grid == (1, 1, 1) and km.rule == "qe:gamma"
    two = "2\n 0 0 0 1\n 0.5 0.5 0.5 3\n"
    three = "3\n 0 0 0 1\n 0.5 0 0 10\n 0 0.5 0 10\n"
    # INPUT_PW:3781-3791 (tpiba is the default when no option is given)
    for kind, body in (("tpiba", two), ("", two), ("crystal", two), ("tpiba_b", two), ("crystal_b", two),
                       ("tpiba_c", three), ("crystal_c", three)):
        f = pwi(tmp_path / ("k%s.pwi" % kind), SYS_SI, base + "K_POINTS %s\n%s" % (kind, body))
        p = qr.parse_input(f)
        assert p.refusal is None, (kind, p.refusal)
        assert p.kpoints.kind == (kind or "tpiba")
        n = int(body.split()[0])
        assert len(p.kpoints.points) == n
        assert p.kpoints.points[1] == ((0.5, 0.5, 0.5, 3.0) if n == 2 else (0.5, 0.0, 0.0, 10.0))
        assert qr.kmesh_of(f) is None
        notes = qr.parse_input(f).notes
        assert any("listed k-points (K_POINTS %s)" % (kind or "tpiba") in x for x in notes), notes
        assert_reasons(notes)
    # tpiba_c and crystal_c need nks = 3 (INPUT_PW:3834 "nks must be 3"; :3846 crystal_c "As tpiba_c")
    for kind in ("tpiba_c", "crystal_c"):
        p = qr.parse_input(pwi(tmp_path / ("bad%s.pwi" % kind), SYS_SI, base + "K_POINTS %s\n%s" % (kind, two)))
        assert p.refusal and "3" in p.refusal
        assert_reasons([p.refusal])
    # a grid > 1 on a non-periodic axis (here 2D from assume_isolated='2D') gives no mesh
    f = pwi(tmp_path / "np.pwi", SYS_SI + "  assume_isolated = '2D'\n", base + "K_POINTS automatic\n 4 4 2 0 0 0\n")
    assert qr.kmesh_of(f) is None
    assert any("non-periodic" in x for x in qr.parse_input(f).notes)


# ------------------------------------------------------------------------------ part 6: values vs XML

def tol(x, digits):
    return max(1e-8 * abs(x), per_digit(digits))


def test_values_vs_xml(tmp_path):
    out = stage("F03_diamond_pbe_scf", tmp_path)
    facts = qr.facts(out)
    # XML <etot> -1.203787410975688e1 Ha (F03 .xml.gz) is the source; F03_diamond_pbe_scf.pwo:260
    # "!    total energy              =     -24.07574822 Ry"
    etot_ha = -1.203787410975688e1
    assert close(facts.energy_ev, etot_ha * HARTREE_TO_EV, 1e-12 * abs(etot_ha * HARTREE_TO_EV))
    assert close(etot_ha * 2, -24.07574822, tol(24.07574822, 8))
    no_xml = qr.facts(stage("F03_diamond_pbe_scf", tmp_path / "nx", xml=False))
    assert close(no_xml.energy_ev, -24.07574822 * RY_TO_EV, 1e-12)
    assert close(no_xml.energy_ev / RY_TO_EV, facts.energy_ev / RY_TO_EV, tol(24.07574822, 8))
    # Fermi: XML <fermi_energy> 5.871475656358962e-1 Ha; .pwo:257 "the Fermi energy is    15.9771 ev"
    fe = qr.fermi(out)
    assert fe.source == "output" and close(fe.energy_ev, 5.871475656358962e-1 * HARTREE_TO_EV, 1e-12)
    assert close(fe.energy_ev, 15.9771, tol(15.9771, 4))
    fe_nx = qr.fermi(tmp_path / "nx" / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwo")
    assert fe_nx.energy_ev == 15.9771
    # F23 (fixed): F23_si_pbe_scf_fixed.pwo:315 "highest occupied level (ev):     6.2297";
    # XML <highestOccupiedLevel> 2.289355026170737e-1 Ha
    f23 = qr.fermi(stage("F23_si_pbe_scf_fixed", tmp_path))
    assert f23.note == "highest occupied level"
    assert close(f23.energy_ev, 2.289355026170737e-1 * HARTREE_TO_EV, 1e-12)
    assert close(f23.energy_ev, 6.2297, tol(6.2297, 4))
    f23nx = qr.fermi(stage("F23_si_pbe_scf_fixed", tmp_path / "nx", xml=False))
    assert f23nx.energy_ev == 6.2297 and f23nx.note == "highest occupied level"

    # D3: F08a_hbn_relax_2d.pwo:737 "DFT-D3 Dispersion         =      -0.01137864 Ry";
    # XML <total_energy><vdW_term> -5.689321809347101e-3 Ha
    ex = qr.extract(stage("F08a_hbn_relax_2d", tmp_path), "m", "c")
    assert close(ex["d3_dispersion_energy_au"], -5.689321809347101e-3, 1e-18)
    assert close(ex["d3_dispersion_energy_ev"], -5.689321809347101e-3 * HARTREE_TO_EV, 1e-15)
    assert close(ex["d3_dispersion_energy_au"] * 2, -0.01137864, tol(0.01137864, 8))
    # total - D3 (contracts/QE.md Q11 "total − D3 (derived)"); XML <etot> -1.341402666376232e1 Ha
    assert close(ex["total_energy_plus_d3_au"], -1.341402666376232e1, 1e-13)
    assert close(ex["total_energy_au"], -1.341402666376232e1 - -5.689321809347101e-3, 1e-13)
    assert ex["total_energy_corrected_au"] == ex["total_energy_plus_d3_au"]
    # forces: XML <forces> z of atom 1 -1.379887986977053e-5 Ha/bohr; F08a_hbn_relax_2d.pwo:746
    # "force =     0.00000000    0.00000000   -0.00002760" (Ry/au)
    fmax = 1.379887986977053e-5 * HARTREE_TO_EV / BOHR_TO_ANGSTROM
    assert close(ex["qe_final_max_force_ev_per_a"], fmax, 1e-15)
    assert close(1.379887986977053e-5 * 2, 0.00002760, per_digit(8))
    # pressure: F03 XML <stress> diagonal 6.239488509795933e-5 Ha/bohr^3; F03_diamond_pbe_scf.pwo:286 "P= 18.36"
    ex3 = qr.extract(out, "m", "c")
    p_gpa = 6.239488509795933e-5 * qr.HA_PER_BOHR3_TO_GPA
    assert close(ex3["qe_final_pressure_gpa"], p_gpa, 1e-9)
    assert close(p_gpa / KBAR_TO_GPA, 18.36, per_digit(2))
    # Ha/bohr^3 -> GPa by hand: 4.3597447222071e-18 J / (0.529177210903e-10 m)^3 / 1e9 = 29421.0157 GPa
    assert close(qr.HA_PER_BOHR3_TO_GPA, HARTREE_TO_J / (BOHR_TO_ANGSTROM * 1e-10) ** 3 / 1e9, 1e-9)
    assert close(qr.HA_PER_BOHR3_TO_GPA, 29421.0157, 1e-4)
    # F03_diamond_pbe_scf.pwo:102 "number of k points=    72" and 72 <ks_energies> in the XML
    assert ex3["qe_kpoints_irreducible"] == 72 and facts.raw["kpoints_irreducible"] == 72
    assert ex3["qe_kpoint_grid"] == "12 12 12 0 0 0"
    assert ex3["qe_ecutwfc_ry"] == 82 and ex3["qe_ecutrho_ry"] == 328        # F03 .pwi:14-15
    # F03_diamond_pbe_scf.pwo:333 "PWSCF        :      2.66s CPU      3.34s WALL"
    assert ex3["wall_time_s"] == 3.34 and facts.raw["wall_time_s"] == 3.34
    # F03_diamond_pbe_scf.pwo:274 "convergence has been achieved in   5 iterations"
    assert facts.scf_cycles == 5 and ex3["scf_cycles"] == 5
    # band gap from the XML eigenvalues with the 0.5 occupation threshold (contracts/QE.md Q11)
    root = __import__("xml.etree.ElementTree", fromlist=["x"]).parse(out.with_suffix(".xml")).getroot()
    occ, empty = [], []
    for ks in root.iter("ks_energies"):
        e = [float(x) for x in ks.find("eigenvalues").text.split()]
        o = [float(x) for x in ks.find("occupations").text.split()]
        occ += [x for x, w in zip(e, o) if w > 0.5]
        empty += [x for x, w in zip(e, o) if w <= 0.5]
    assert close(ex3["band_gap"], (min(empty) - max(occ)) * HARTREE_TO_EV, 1e-12)

    # F05: E(final scf) - E(Final enthalpy) = (-24.07583790 - (-24.0758397051)) Ry * 13605.693 meV/Ry / 2 atoms
    # = 0.01228 meV/atom (F05_diamond_vcrelax.pwo:828 "!", :623 "Final enthalpy"; PQ_H0 §5 F5)
    f5 = qr.facts(stage("F05_diamond_vcrelax", tmp_path))
    drift = (-24.07583790 - -24.0758397051) * RY_TO_EV * 1000 / 2
    assert close(drift, 0.01228, 5e-6)
    assert close(f5.raw["basis_drift_mev_per_atom"], drift, per_digit(8) * RY_TO_EV * 1000 / 2)
    assert f5.error_class == "OPT_CONVERGED" and qc.BASIS_DRIFT_MEV_PER_ATOM == 1.0
    ex5 = qr.extract(tmp_path / "F05_diamond_vcrelax" / "F05_diamond_vcrelax.pwo", "m", "c")
    assert ex5["qe_basis_drift_mev_per_atom"] == f5.raw["basis_drift_mev_per_atom"]
    # F05_diamond_vcrelax.pwo:618 "bfgs converged in   4 scf cycles and   2 bfgs steps"; XML <n_opt_steps> 2
    assert ex5["optimization_converged"] is True and ex5["optimization_cycles"] == 4

    # F12 (no XML, not a hybrid): F12_si_pbesol_d3bj.pwo:492 "DFT-D3 Dispersion         =      -0.03987425 Ry"
    ex12 = qr.extract(stage("F12_si_pbesol_d3bj", tmp_path), "m", "c")
    assert close(ex12["d3_dispersion_energy_ev"], -0.03987425 * RY_TO_EV, 1e-12)
    # :482 "!    total energy              =     -16.96563588 Ry"
    assert close(ex12["total_energy_plus_d3_ev"], -16.96563588 * RY_TO_EV, 1e-12)
    # a hybrid without XML: the final "!!" block prints no components (contracts/QE.md Q11 E4) -> None
    ex9 = qr.extract(stage("F09_hbn_hse06_2d", tmp_path), "m", "c")
    assert ex9["d3_dispersion_energy_ev"] is None
    # F09_hbn_hse06_2d.pwo:460 "!!" -26.54271249 Ry (PQ_H0 §5 F9)
    assert close(ex9["total_energy_plus_d3_ev"], -26.54271249 * RY_TO_EV, 1e-12)
    assert_reasons(ex9.get("qe_notes") or [])


# --------------------------------------------------------------------------- part 7: structure and box

def test_final_structure_and_box(tmp_path):
    # F05 XML output/atomic_structure/cell a1 = (-5.157202170399096e-17, 3.375370126449726e0, 3.375370126449726e0) bohr
    s5 = qr.final_structure(stage("F05_diamond_vcrelax", tmp_path))
    want = (-5.157202170399096e-17 * BOHR_TO_ANGSTROM, 3.375370126449726 * BOHR_TO_ANGSTROM,
            3.375370126449726 * BOHR_TO_ANGSTROM)
    assert vclose(s5.lattice[0], want, 1e-14) and s5.pbc == (True, True, True)
    # F08b: 2D from assume_isolated='2D'; a = 2.507703377 Å (PQ_H0 §5 F8b), XML a1 x 4.738872583932741e0 bohr
    s8 = qr.final_structure(stage("F08b_hbn_vcrelax_2dxy", tmp_path))
    assert s8.pbc == (True, True, False) and s8.lattice[2] is None
    assert close(_norm(s8.lattice[0]), 4.738872583932741 * BOHR_TO_ANGSTROM, 1e-12)
    assert close(_norm(s8.lattice[0]), 2.507703377, per_digit(9))
    # F24_v20 with a sidecar periodicity 1 (contracts/QE.md Q4 "Reading back"; brief §1.4)
    out = stage("F24_polyacetylene_v20", tmp_path)
    out.with_suffix(".mace.json").write_text(json.dumps({"schema": 1, "periodicity": 1}))
    s24 = qr.final_structure(out)
    assert s24.pbc == (True, False, False) and s24.lattice[1] is None and s24.lattice[2] is None
    assert qr.input_structure(out.with_suffix(".pwi")).pbc == (True, False, False)
    # F24_vc_x: OPT_MAXSTEP without XML; last stdout block F24_polyacetylene_vc_x.pwo:474-477
    # "2.459887406 0 0 / 0 22.840590000 0 / 0 0 20.000073000" (b and c equal the input's: PQ_H0 §5 F24)
    out = stage("F24_polyacetylene_vc_x", tmp_path)
    raw = qr.final_structure(out)
    assert raw.pbc == (True, True, True)
    assert close(raw.lattice[0][0], 2.459887406, 1e-12)
    assert close(raw.lattice[1][1], 22.840590000, 1e-12) and close(raw.lattice[2][2], 20.000073000, 1e-12)
    inp = qr.parse_input(out.with_suffix(".pwi"))
    assert inp.cell_A[1] == (0.0, 22.84059, 0.0) and inp.cell_A[2] == (0.0, 0.0, 20.000073)
    # :479-482 the last ATOMIC_POSITIONS (crystal) block: C -0.0047695860 0.5142789960 0.4999981750
    assert vclose(raw.positions[0], (-0.0047695860 * 2.459887406, 0.5142789960 * 22.84059,
                                     0.4999981750 * 20.000073), 1e-9)
    out.with_suffix(".mace.json").write_text(json.dumps({"schema": 1, "periodicity": 1}))
    s1 = qr.final_structure(out)
    assert s1.pbc == (True, False, False) and close(s1.lattice[0][0], 2.459887406, 1e-12)
    assert s1.lattice[1] is None and s1.lattice[2] is None
    # F26: 0D from 'mt' (F26_ec_mt_vac20.pwo:59 "Assuming isolated system, Martyna-Tuckerman method"), nat 10
    out = stage("F26_ec_mt_vac20", tmp_path)
    s26 = qr.final_structure(out)
    assert s26.pbc == (False, False, False) and s26.n_sites == 10 and s26.lattice == (None, None, None)
    ex = qr.extract(out, "m", "c")
    assert ex["qe_final_pressure_gpa"] is None and ex["qe_final_stress_gpa"] is None
    # F04 prints "Begin final coordinates" twice (F04_diamond_relax.pwo:439, :526): without XML the last block
    out = stage("F04_diamond_relax", tmp_path, xml=False)
    s4 = qr.final_structure(out)
    cell4 = qr.parse_input(out.with_suffix(".pwi")).cell_A
    # :530 "C                0.2471938323        0.2528061677        0.2528061677" (crystal)
    want = [0.2471938323 * cell4[0][j] + 0.2528061677 * cell4[1][j] + 0.2528061677 * cell4[2][j] for j in range(3)]
    assert vclose(s4.positions[1], want, 1e-9)
    # moments by SiteMagnetization@atom: F10 XML 2.364079372092823e0; F11_nio_afm_741 XML atoms 1-4
    s10 = qr.final_structure(stage("F10_fe_bcc_fm", tmp_path))
    assert s10.magmoms == (2.364079372092823,)
    s11 = qr.final_structure(stage("F11_nio_afm_741", tmp_path))
    assert s11.magmoms == (1.380587435316721, -1.380575818205642, -5.700746258351942e-6, -5.700746258518564e-6)
    assert s11.labels == ("Ni1", "Ni2", "O", "O") and s11.numbers == (28, 28, 8, 8)


def test_stdout_fallbacks(tmp_path):
    """Without the XML: stress, forces, magnetization and the header geometry come from the stdout."""
    ex = qr.extract(stage("F03_diamond_pbe_scf", tmp_path, xml=False), "m", "c")
    # F03_diamond_pbe_scf.pwo:287 "0.00012479   0.00000000   0.00000000" (Ry/bohr^3) -> GPa: x 29421.0157 / 2
    assert close(ex["qe_final_pressure_gpa"], 0.00012479 * qr.HA_PER_BOHR3_TO_GPA / 2, 1e-9)
    assert close(ex["qe_final_pressure_gpa"] / KBAR_TO_GPA, 18.36, per_digit(2) + per_digit(8) * 147105.08)
    assert ex["qe_final_max_force_ev_per_a"] == 0.0           # :276-277 every component prints 0.00000000
    out = stage("F10_fe_bcc_fm", tmp_path, xml=False)
    f = qr.facts(out)
    # F10_fe_bcc_fm.pwo:242-243 "total magnetization = 2.29", "absolute magnetization = 2.45 Bohr mag/cell"
    assert (f.raw["total_magnetization_mub"], f.raw["absolute_magnetization_mub"]) == (2.29, 2.45)
    # :221 "atom   1 (R=0.413)  charge= 14.4204  magn=  2.3641"
    assert f.final_structure.magmoms == (2.3641,)
    fx = qr.facts(stage("F10_fe_bcc_fm", tmp_path / "x"))
    # F10 XML <magnetization><total> 2.292093493936330e0, <absolute> 2.451714135560923e0
    assert (fx.raw["total_magnetization_mub"], fx.raw["absolute_magnetization_mub"]) == (2.29209349393633,
                                                                                           2.451714135560923)
    # F11_nio_afm_72 (7.2, no input, no XML): the header geometry, F11_nio_afm_72.pwo:46 alat 9.6512 a.u.,
    # :64-66 a(1..3), :130-133 tau(1..4) "Ni1 ... Ni2 ... O ... O"
    s = qr.final_structure(stage("F11_nio_afm_72", tmp_path))
    assert s.labels == ("Ni1", "Ni2", "O", "O") and s.numbers == (28, 28, 8, 8)
    a = 9.6512 * BOHR_TO_ANGSTROM
    assert vclose(s.lattice[0], (0.288675 * a, 0.166667 * a, 0.942809 * a), 1e-12)
    assert vclose(s.positions[1], (0.0, 0.0, 1.4142136 * a), 1e-12)


def test_basis_drift_rows(tmp_path):
    out = stage("F05_diamond_vcrelax", tmp_path)
    text = out.read_text()
    # F05_diamond_vcrelax.pwo:828 "!    total energy              =     -24.07583790 Ry"; raised by 0.001 Ry the drift is
    # (0.001 + 1.8051e-6) Ry * 13605.693 meV/Ry / 2 atoms = 6.81 meV/atom > BASIS_DRIFT_MEV_PER_ATOM
    final = "!    total energy              =     -24.07583790 Ry"
    assert text.count(final) == 1
    out.write_text(text.replace(final, "!    total energy              =     -24.07483790 Ry"))
    out.with_suffix(".xml").unlink()
    assert qc.classify(out) == ("completed", "OPT_BASIS_DRIFT")
    drift = qr.facts(out).raw["basis_drift_mev_per_atom"]
    assert close(drift, (0.001 + 1.8051e-6) * RY_TO_EV * 1000 / 2, 1e-6)
    # with &CELL press = 10 kbar the enthalpy holds PV: PV = 10 kbar / 147105.08 kbar per Ry/bohr^3 (hand:
    # 29421.0157 GPa / 2 * 10) * 76.91202 bohr^3 (F05_diamond_vcrelax.pwo:626) = 5.22837e-3 Ry
    pv = 10 / (qr.HA_PER_BOHR3_TO_GPA / 2 / KBAR_TO_GPA) * 76.91202
    assert close(pv, 5.22837e-3, 1e-8)
    enthalpy = "     Final enthalpy           =     -24.0758397051 Ry"
    out.write_text(text.replace(enthalpy, "     Final enthalpy           =     %.10f Ry" % (-24.0758397051 + pv)))
    out.with_suffix(".pwi").write_text(out.with_suffix(".pwi").read_text().replace("&CELL\n", "&CELL\n  press = 10.0\n"))
    assert qc.press_kbar_of(out) == 10.0
    assert qc.classify(out) == ("completed", "OPT_CONVERGED")
    assert close(qr.facts(out).raw["basis_drift_mev_per_atom"], 0.01228, 5e-5)


# ------------------------------------------------------------------- part 8: units, versions, symmetry

def test_units_versions_symmetry(tmp_path):
    ex = qr.extract(stage("F03_diamond_pbe_scf", tmp_path), "m", "c")
    for key in ("total_energy_plus_d3", "total_energy", "total_energy_corrected"):
        assert close(ex[key + "_ev"], ex[key + "_au"] * HARTREE_TO_EV, 1e-12), key
    assert close(ex["fermi_energy_au"], 5.871475656358962e-1, 1e-16)      # F03 XML <fermi_energy>
    assert close(RY_TO_EV, HARTREE_TO_EV / 2, 0.0)
    # banners (PQ_H0 §2): "Program PWSCF v.7.2", "v.7.3", "v.7.3.1", "v.7.4.1" at byte 6 of each F01 .pwo
    for fid, version in (("F01_banner_72", "7.2"), ("F01_banner_73", "7.3"), ("F01_banner_731", "7.3.1"),
                         ("F01_banner_741", "7.4.1")):
        assert qr.detect_version((DATA / fid / (fid + ".pwo")).read_text()) == version
    assert qr.detect_version("QuantumESPRESSO/7.4.1-foss-2023b") == "7.4.1"
    assert qr.detect_version("no banner") is None
    # both float spellings (PQ_H0 §2): 7.2 writes 1.380587435465681E+00, 7.4.1 writes 1.380587435316721e0
    out = stage("F11_nio_afm_741", tmp_path)
    xml = out.with_suffix(".xml")
    xml.write_text(xml.read_text().replace("1.380587435316721e0", "1.380587435465681E+00"))
    assert qr.final_structure(out).magmoms[0] == 1.380587435465681
    # Sym. Ops. lines (PQ-C brief §0 row 10): F03_diamond_pbe_scf.pwo:92, F10_fe_bcc_fm.pwo:94,
    # F04_diamond_relax.pwo:96, F08a_hbn_relax_2d.pwo:109, F08b_hbn_vcrelax_2dxy.pwo:110 and :824 (last),
    # F24_polyacetylene_v20.pwo:99, F26_ec_mt_vac20.pwo:120 "No symmetry found" (summary.f90:496-497: nsym <= 1)
    for fid, ops, frac in (("F03_diamond_pbe_scf", 48, 24), ("F10_fe_bcc_fm", 48, 0), ("F04_diamond_relax", 4, 0),
                           ("F08a_hbn_relax_2d", 6, 0), ("F08b_hbn_vcrelax_2dxy", 12, 0),
                           ("F24_polyacetylene_v20", 2, 0), ("F26_ec_mt_vac20", 1, 0)):
        raw = qr.facts(stage(fid, tmp_path / "s")).raw
        assert (raw["sym_ops"], raw["sym_ops_fractional"]) == (ops, frac), fid
    raw = qr.facts(tmp_path / "s" / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwo").raw
    assert raw["sym_ops_line"] == "48 Sym. Ops., with inversion, found (24 have fractional translation)"
    assert qr.extract(tmp_path / "s" / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwo", "m", "c")["qe_sym_ops"] == 48
    # summary.f90:516-519 "(note: N additional sym.ops. were found but ignored" (source only)
    assert qr.symmetry_count("      4 Sym. Ops. (no inversion) found\n     (note:  2 additional sym.ops. were found "
                             "but ignored\n")["sym_ops_ignored"] == 2


# ------------------------------------------------------------------------- part 9: intent from inputs

SYS_D3 = SYS_SI + "  vdw_corr = 'dft-d3'\n"
CARDS_SI = SPECIES_SI + "CELL_PARAMETERS angstrom\n 0 2.7155 2.7155\n 2.7155 0 2.7155\n 2.7155 2.7155 0\n" \
    "ATOMIC_POSITIONS crystal\n Si 0 0 0\n Si 0.25 0.25 0.25\nK_POINTS automatic\n 4 4 4 0 0 0\n"


def test_intent_from_input(tmp_path, monkeypatch):
    # INPUT_PW:1875-1902 dftd3_version default 3 (zero damping), 4 = BJ; dftd3_threebody default TRUE
    def disp(system):
        return qr.dispersion_of(qr.parse_input(pwi(tmp_path / "d.pwi", system, CARDS_SI)))
    assert disp(SYS_D3) == "D3ZERO-3B"
    assert disp(SYS_D3 + "  dftd3_version = 4\n  dftd3_threebody = .false.\n") == "D3BJ"
    assert disp(SYS_D3.replace("dft-d3", "Grimme-D3") + "  dftd3_version = 4\n") == "D3BJ-3B"
    assert disp(SYS_D3.replace("dft-d3", "DFT-D3") + "  dftd3_threebody = .false.\n") == "D3ZERO"
    # F12_si_pbesol_d3bj.pwi: dftd3_version = 4, dftd3_threebody = .false.
    assert qr.dispersion_of(qr.parse_input(stage("F12_si_pbesol_d3bj", tmp_path).with_suffix(".pwi"))) == "D3BJ"
    for v in (2, 5, 6):
        p = qr.parse_input(pwi(tmp_path / "v.pwi", SYS_D3 + "  dftd3_version = %d\n" % v, CARDS_SI))
        assert qr.dispersion_of(p) is None and "dftd3_version=%d" % v in p.unvalidated_features
    # INPUT_PW:1789-1830 every non-D3 spelling: D2 (:1800), TS (:1813), MBD (:1821) are MACE names since PQ-B2c's
    # probes (capabilities.VDW_CORR); XDM (:1828) stays recorded; plus the obsolescent logicals
    for name, spellings in (("D2", ("grimme-d2", "Grimme-D2", "DFT-D", "dft-d")),
                            ("TS", ("TS", "ts", "ts-vdw", "ts-vdW", "tkatchenko-scheffler")),
                            ("MBD", ("MBD", "mbd", "many-body-dispersion", "mbd_vdw"))):
        for spelling in spellings:
            p = qr.parse_input(pwi(tmp_path / "o.pwi", SYS_SI + "  vdw_corr = '%s'\n" % spelling, CARDS_SI))
            assert qr.dispersion_of(p) == name and not p.unvalidated_features, spelling
    for spelling in ("XDM", "xdm"):
        p = qr.parse_input(pwi(tmp_path / "o.pwi", SYS_SI + "  vdw_corr = '%s'\n" % spelling, CARDS_SI))
        assert qr.dispersion_of(p) is None and "vdw_corr=%s" % spelling in p.unvalidated_features, spelling
    for logical in ("london", "xdm"):
        p = qr.parse_input(pwi(tmp_path / "o.pwi", SYS_SI + "  %s = .true.\n" % logical, CARDS_SI))
        assert "%s=.true." % logical in p.unvalidated_features
    # spin: INPUT_PW:1142 nspin (default 1), :1203 noncolin, :1590 lspinorb
    assert qr.intent_from_input(pwi(tmp_path / "s1.pwi", SYS_SI, CARDS_SI)).spin_mode == "closed"
    assert qr.intent_from_input(pwi(tmp_path / "s2.pwi", SYS_SI + "  nspin = 2\n", CARDS_SI)).spin_mode == "collinear"
    for flag in ("noncolin", "lspinorb"):
        f = pwi(tmp_path / ("nc%s.pwi" % flag), SYS_SI + "  %s = .true.\n" % flag, CARDS_SI)
        intent = qr.intent_from_input(f)
        p = qr.parse_input(f)
        assert intent.spin_mode == "collinear" and p.spin_mode_input == "noncollinear"
        assert any("N4" in n for n in p.notes) and "%s=.true." % flag in p.unvalidated_features
    # HSESOL / PBESOL0 short names: pw.x takes them as a broken functional (PQ_H0 §8, §13 item 4)
    for name in ("HSESOL", "pbesol0"):
        f = pwi(tmp_path / "h.pwi", SYS_SI + "  input_dft = '%s'\n" % name, CARDS_SI)
        assert qr.intent_from_input(f).method is None
        assert "pw.x accepts %s as a broken functional; not a MACE name" % name.upper() in qr.parse_input(f).notes
    # recorded only: tot_charge, a HUBBARD card, tefield (INPUT_PW:779, :4307, brief §1.3)
    f = pwi(tmp_path / "r.pwi", SYS_SI + "  tot_charge = 1\n", CARDS_SI + "HUBBARD {ortho-atomic}\n U Si-3p 1.0\n",
            control="  calculation = 'scf'\n  tefield = .true.\n")
    p = qr.parse_input(f)
    assert p.refusal is None
    assert {"tot_charge=1", "HUBBARD", "tefield=.true."} <= set(p.unvalidated_features)
    assert list(p.unvalidated_features) == sorted(p.unvalidated_features)
    assert qr.intent_from_input(f).charge is None
    assert_reasons(p.notes)
    # a sidecar's method (run.method_json) when there is no input_dft
    sc = pwi(tmp_path / "sc.pwi", SYS_D3 + "  dftd3_version = 4\n", CARDS_SI)
    method = {"method_class": "dft", "name": "PBE", "rung": "GGA", "source": "d12_constants"}
    sc.with_suffix(".mace.json").write_text(json.dumps({"schema": 1, "periodicity": 3,
                                                        "run": {"method_json": json.dumps(method)}}))
    intent = qr.intent_from_input(sc)
    assert intent.method.name == "PBE" and intent.method.dispersion == "D3BJ-3B"
    assert intent.kmesh.grid == (4, 4, 4) and intent.kmesh.rule == "qe:automatic"
    assert qr.intent_from_input(pwi(tmp_path / "nm.pwi", SYS_SI, CARDS_SI)).method is None
    # xml_source_path: INPUT_PW:285 prefix 'pwscf', :260-263 outdir $ESPRESSO_TMPDIR else './' (PQ_H0 §5 F27)
    f27 = stage("F27_handwritten_default_outdir", tmp_path).with_suffix(".pwi")
    monkeypatch.delenv("ESPRESSO_TMPDIR", raising=False)
    assert qr.xml_source_path(f27) == f27.parent / "pwscf.save" / "data-file-schema.xml"
    monkeypatch.setenv("ESPRESSO_TMPDIR", str(tmp_path / "scr"))
    assert qr.xml_source_path(f27) == tmp_path / "scr" / "pwscf.save" / "data-file-schema.xml"
    f05 = stage("F05_diamond_vcrelax", tmp_path).with_suffix(".pwi")      # prefix 'pwscf', outdir './out'
    assert qr.xml_source_path(f05) == f05.parent / "out" / "pwscf.save" / "data-file-schema.xml"


def test_intent_qe_input_dft(tmp_path):
    dft = pytest.importorskip("mace.methods.dft")
    if not hasattr(dft, "QE_INPUT_DFT"):
        pytest.skip("PQ-A's QE_INPUT_DFT not merged")
    # QE_INPUT_DFT is one-to-one (PQ-A brief: {"PBE": "PBE", "PBESOL": "PBESOL"} in W15)
    assert len(set(v.upper() for v in dft.QE_INPUT_DFT.values())) == len(dft.QE_INPUT_DFT)
    # F03's input names no input_dft; with input_dft = 'PBE' the method is PBE
    f = pwi(tmp_path / "pbe.pwi", SYS_SI + "  input_dft = 'pbe'\n", CARDS_SI)
    assert qr.intent_from_input(f).method.name == "PBE"


# ------------------------------------------------------------------------------- part 10: import light

def test_import_light():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    code = ("import sys, mace.codes.qe.read, mace.codes.qe.classify; "
            "print(sorted(m for m in ('numpy', 'spglib', 'ase') if m in sys.modules))")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"
