"""The CPHF tensor from the components CRYSTAL prints (UXR2-b row 1, U-008).

A plain CPHF run prints only the components symmetry does not relate: the suite's diamond prints XX
(26.2346, 5.3870, 4.3870) and then its own principal values, 5.387002 three times; the hBN slab
prints XX and ZZ. MACE built the 3x3 tensor from zeros: diamond read eps_yy = eps_zz = 0,
"unphysical", and a third of its polarizability. mace.elastic.tensor.cphf_fill reads which diagonal
components are printed and completes XX alone (cubic) and XX with ZZ (YY = XX); every reader of the
tensor (optics.summary, views.document, born.dielectric_response, tensor.piezo) goes through it.

Every number asserted stands in a real CRYSTAL output: the suite's runs, tests/data/intcphf, and
the three plain-CPHF runs of tests/data/uxr2_cphf (bulk hBN, MgO strained to c = 1.05 a and to
a, 1.03 a, 1.06 a; README.txt there). The one form with no output behind it is test (e)'s guard.
"""
import lzma
import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO_ROOT
from mace.elastic import analysis as A
from mace.elastic import tensor as T
from mace.elastic import views as V

SUITE = REPO_ROOT / "examples" / "suite"
INTCPHF = REPO_ROOT / "tests" / "data" / "intcphf"
RUNS = REPO_ROOT / "tests" / "data" / "uxr2_cphf"
MACE_CLI = REPO_ROOT / "mace_cli"
DIAMOND_CPHF = "2-dense-3d/diamond/CPHF/diamond_cphf.out.xz"
DIAMOND_FREQ = "2-dense-3d/diamond/FREQ/diamond_freq.out.xz"


def _suite(rel):
    return lzma.open(SUITE / rel, "rt").read()


def _first(rows):
    return [r for r in rows if r["frequency_ev"] == rows[0]["frequency_ev"]]


def _diag(m):
    return [m[0][0], m[1][1], m[2][2]]


def _off(m):
    return [m[0][1], m[0][2], m[1][2], m[1][0], m[2][0], m[2][1]]


def _cli(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "elastic", name], cwd=str(tmp_path),
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout + p.stderr


# (a) and (b): the cubic plain-CPHF run ---------------------------------------------------------------
def test_a_mace_analyze_elastic_completes_diamond(tmp_path):
    out = _cli(tmp_path, "diamond_cphf.out", _suite(DIAMOND_CPHF))
    assert "unphysical" not in out, out
    # CRYSTAL: REFRACTIVE INDICES AA 2.320992E+00 BB 2.320992E+00 CC 2.320992E+00
    assert "n 2.3210, 2.3210, 2.3210 (isotropic" in out, out
    assert "  not printed by CRYSTAL, equal by symmetry: YY = XX, ZZ = XX" in out, out


def test_b_the_document_s_three_tables_and_principal_axes_of_diamond():
    text = _suite(DIAMOND_CPHF)
    doc = V.document(text)
    c = doc["cphf"]
    assert _diag(c["epsilon"]) == [5.387] * 3            # CRYSTAL's principal values 5.387002 x 3
    assert _diag(c["alpha"]) == [26.2346] * 3            # printed XX 26.2346
    assert _diag(c["chi1"]) == [4.387] * 3
    for k in ("epsilon", "alpha", "chi1"):
        assert _off(c[k]) == [0.0] * 6, k
    pr = doc["data"]["optics"]["principal"]
    assert pr["optical_class"] == "isotropic" and not pr.get("unphysical")
    assert pr["epsilon"] == [pytest.approx(5.387002, abs=1e-4)] * 3
    assert pr["n"] == [pytest.approx(2.320992, abs=1e-4)] * 3
    assert doc["data"]["optics"]["equal_by_symmetry"] == {"YY": "XX", "ZZ": "XX"}
    assert not any("unphysical" in w for w in A.warnings(doc["data"]))


# (c): no change where CRYSTAL prints every component ---------------------------------------------------
def test_c_freq_runs_keep_every_printed_component():
    text = _suite(DIAMOND_FREQ)
    d = A.analyze(text)
    ei = d["born"]["epsilon_inf"]
    assert np.trace(ei) / 3 == pytest.approx(5.3901, abs=5e-5)      # XX = YY = ZZ = 5.3901
    agbr = V.document((INTCPHF / "agbr_freq.out").read_text())["cphf"]
    assert agbr["alpha"][2][2] == 61.8264 and agbr["alpha"][0][0] == 61.8265     # zz is not overwritten by xx
    ag2br2 = V.document((INTCPHF / "ag2br2_freq.out").read_text())
    assert _diag(ag2br2["cphf"]["epsilon"]) == [3.0066, 3.0066, 3.0988]
    assert "equal_by_symmetry" not in ag2br2["data"]["optics"]


def test_c_the_fill_of_a_run_that_prints_everything_is_empty():
    d = A.analyze(_suite(DIAMOND_FREQ))
    assert T.cphf_fill(_first(d["dielectric"]["components"]), d["dielectric"].get("principal_epsilon")) == {}


# (d): the second arm on the hBN slab's rows (function level) -------------------------------------------
def test_d_the_slab_s_xx_and_zz_give_yy_equal_to_xx():
    rows = _first(A.analyze(_suite("3-slab-2d/hBN/CPHF/hBN_cphf.out.xz"))["polarizability"]["components"])
    assert sorted(r["component"] for r in rows) == ["XX", "ZZ"]
    fill = T.cphf_fill(rows)
    assert fill == {"YY": "XX"}
    a = V.tensor3(rows, "alpha", fill)
    assert _diag(a) == [30.5905, 30.5905, 4.7404] and _off(a) == [0.0] * 6
    freq = _first(A.analyze(_suite("3-slab-2d/hBN/FREQ/hBN_freq.out.xz"))["polarizability"]["components"])
    assert T.cphf_fill(freq) == {}
    assert V.tensor3(freq, "alpha", {})[1][1] == 30.5969       # CRYSTAL's own YY, where it computes Y


# (e): the guard (no CRYSTAL output prints these forms; built in memory) ------------------------------
def test_e_a_set_the_rule_does_not_complete_is_not_shown_or_stored():
    """The only case without a real output behind its form: diamond's FREQ rows with ZZ taken out
    (XX and YY printed) and diamond's CPHF rows against principal values they cannot have."""
    text = _suite(DIAMOND_FREQ)
    i = text.index("(INDEPENDENT COMPONENTS)")
    j = text.index("  0.000   ZZ", i)
    cut = text[:j] + text[text.index("\n", j) + 1:]
    d = A.analyze(cut)
    assert sorted(r["component"] for r in _first(d["dielectric"]["components"])) == ["XX", "XY", "XZ", "YY", "YZ"]
    assert T.cphf_fill(_first(d["dielectric"]["components"]), d["dielectric"].get("principal_epsilon")) is None
    opt = d["optics"]
    assert "principal" not in opt
    assert any(w.startswith("CRYSTAL printed only XX, YY of this tensor, a form MACE does not complete") for w in opt["warnings"])
    assert not any("unphysical" in w for w in opt["warnings"])
    assert "cphf" not in V.document(cut)
    assert "epsilon_inf" not in (d.get("born") or {})
    assert "epsilon_inf" in (A.analyze(text).get("born") or {})           # the uncut run has it
    rows = _first(A.analyze(_suite(DIAMOND_CPHF))["dielectric"]["components"])
    assert T.cphf_fill(rows, [5.387002] * 3) == {"YY": "XX", "ZZ": "XX"}
    assert T.cphf_fill(rows, [5.387, 5.387, 4.0]) is None                  # the run-time check


# 0c's real runs: bulk hBN (P6_3/mmc) and MgO strained to c = 1.05 a (I4/mmm) print XX and ZZ; MgO
# strained to a, 1.03 a, 1.06 a (Fmmm) prints XX, YY and ZZ ---------------------------------------------
def _crystal(text):
    d = A.analyze(text)
    de = d["dielectric"]
    return d, de, _first(de["components"])


@pytest.mark.parametrize("name", ["hbn_cphf.out", "mgo_tet_cphf.out"])
def test_d_a_3d_uniaxial_plain_cphf_is_completed(tmp_path, name):
    text = (RUNS / name).read_text()
    d, de, rows = _crystal(text)
    printed = {r["component"]: r for r in rows}
    assert sorted(c for c in printed if c[0] == c[1]) == ["XX", "ZZ"]
    assert T.cphf_fill(rows, de["principal_epsilon"]) == {"YY": "XX"}
    doc = V.document(text)
    e = doc["cphf"]["epsilon"]
    assert _diag(e) == [printed["XX"]["epsilon"], printed["XX"]["epsilon"], printed["ZZ"]["epsilon"]]
    assert sorted(np.linalg.eigvalsh(np.array(e))) == pytest.approx(sorted(de["principal_epsilon"]), abs=1e-4)
    pr = d["optics"]["principal"]
    assert pr["optical_class"] == "uniaxial" and not pr.get("unphysical") and not pr.get("symmetry_mismatch")
    assert sorted(pr["n"]) == pytest.approx(sorted(de["refractive_indices"]), abs=1e-4)
    out = _cli(tmp_path, name, text)
    assert "unphysical" not in out and "(uniaxial" in out, out
    assert "  not printed by CRYSTAL, equal by symmetry: YY = XX" in out, out
    n = ", ".join(f"{x:.4f}" for x in pr["n"])
    assert f"n {n} (uniaxial" in out, out


def test_f_the_orthorhombic_run_prints_three_and_nothing_is_filled():
    text = (RUNS / "mgo_ort_cphf.out").read_text()
    d, de, rows = _crystal(text)
    printed = {r["component"]: r for r in rows}
    assert {"XX", "YY", "ZZ"} <= set(printed)
    assert T.cphf_fill(rows, de["principal_epsilon"]) == {}
    e = V.document(text)["cphf"]["epsilon"]
    assert _diag(e) == [printed[c]["epsilon"] for c in ("XX", "YY", "ZZ")]
    assert sorted(d["optics"]["principal"]["epsilon"]) == pytest.approx(sorted(de["principal_epsilon"]), abs=1e-4)
    assert "equal_by_symmetry" not in d["optics"]
