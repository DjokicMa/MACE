"""The cross-code handoff on the real codes (contracts/MIXED.md §2, §7; CORE §8, §12; QE.md QC1, QC2; PX-A).

``check_handoff`` and ``check_edge`` (``mace/codes/handoff.py``) for the six CRYSTAL / QE / LAMMPS pairs and
the three same-code edges, on committed outputs assembled in ``tmp_path`` (never product code reading
``.gz``): CRYSTAL decks and outputs from ``tests/data``, QE runs from ``tests/data/qe`` (gunzipped here),
LAMMPS runs by PL-C's MANIFEST assembly rule (``test_codes_lammps_read.assemble``). One case reads a real
spin-polarized CRYSTAL output from the ``test/`` corpus and is skipped without it.

Stand-ins, each documented where it is used: the committed QE runs are hand runs without MACE's sidecar, so
their method (the ``.pwo``'s "Exchange-correlation=" line) is given through the sidecar's ``run.method_json``
that a MACE-written run records (``qe/read.py:633-635``); a CRYSTAL parent's method, spin mode or net charge
that no committed deck has is given through ``CrystalBackend.intent_from_input`` (as
``tests/test_core_handoff.py:779-782`` does).
"""
import dataclasses
import gzip
import json
import shutil
import string
from pathlib import Path

import pytest

from mace import codes
from mace.codes import base
from mace.codes import handoff as H
from mace.codes import schema
from mace.codes.crystal.backend import CrystalBackend
from mace.codes.lammps.backend import LammpsBackend
from mace.codes.qe import capabilities as qe_caps
from mace.codes.qe.backend import QEBackend
from mace.core import refusal
from mace.core.calculation import CalculationSpec, intent_of
from mace.core.dynamics import MDIntent
from mace.core.handoff import KMESH_NOT_CARRIED, Ask, map_intent
from mace.core.intent import Intent
from mace.core.kmesh import map_kmesh
from mace.core.methods import banner_lines, closest_match
from mace.core.run import RunHandle
from mace.core.selection import OfferContext, PartialSelection
from mace.core.trajectory import FrameRule
from mace.methods import descriptor
from test_codes_lammps_read import assemble

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "tests" / "data"
QE_DATA = DATA / "qe"
CORPUS = REPO_ROOT / "test"
LAST = FrameRule("last")
LIBXC = OfferContext(site_features={"qe": frozenset({"libxc"})})
NO_LIBXC = OfferContext(site_features={"qe": frozenset()})
MDI = MDIntent(ensemble="nvt", temperature_k=300.0, timestep_fs=1.0, steps=100)


# --- parents assembled in tmp_path ----------------------------------------------------------------

def crystal_run(tmp_path, folder, stem, suffixes=(".d12", ".out"), src_suffix=None, edit=None, tag=""):
    """A CRYSTAL run folder: ``folder/stem<suffix>`` copied as ``stem<suffix>`` (``src_suffix`` maps a suffix to
    the committed file's own, e.g. ``polyyne.d12.txt``); ``edit`` rewrites the output text (a documented copy)."""
    d = tmp_path / ("crystal_" + stem + tag)
    d.mkdir()
    for suffix in suffixes:
        shutil.copy(DATA / folder / (stem + (src_suffix or {}).get(suffix, suffix)), d / (stem + suffix))
    if edit is not None:
        out = d / (stem + ".out")
        out.write_text(edit(out.read_text(errors="replace")))
    return RunHandle("mat1", code="crystal", work_dir=str(d), job_name=stem)


def qe_run(tmp_path, fid, method=None, tag=""):
    """A QE run folder from ``tests/data/qe/<fid>``; ``method`` goes into the sidecar's ``run.method_json``."""
    d = tmp_path / ("qe_" + fid + tag)
    d.mkdir()
    for p in sorted((QE_DATA / fid).iterdir()):
        name = p.name[:-3] if p.name.endswith(".gz") else p.name
        (d / name).write_bytes(gzip.decompress(p.read_bytes()) if p.name.endswith(".gz") else p.read_bytes())
    if method is not None:
        (d / (fid + ".mace.json")).write_text(json.dumps({"run": {"method_json": descriptor(method).to_dict()}}))
    return RunHandle("mat1", code="qe", work_dir=str(d), job_name=fid)


def lammps_run(tmp_path, rid, *, user_supercell=False):
    """A LAMMPS run folder by PL-C's MANIFEST rule; ``user_supercell`` makes the sidecar's ``lammps.supercell``
    origin ``user`` (a documented edited copy: the committed sidecars record origin ``policy``)."""
    d = tmp_path / ("lammps_" + rid)
    assemble(rid, d)
    if user_supercell:
        side = d / "job.mace.json"
        doc = json.loads(side.read_text(encoding="utf-8"))
        assert doc["run"]["options"]["lammps.supercell"]["origin"] == "policy"
        doc["run"]["options"]["lammps.supercell"]["origin"] = "user"
        side.write_text(json.dumps(doc), encoding="utf-8")
    return RunHandle("mat1", code="lammps", work_dir=str(d), job_name="job")


def spec(code, kind, method, md=None, **settings):
    return CalculationSpec(method=descriptor(method), calc_type=kind, code=code, settings=settings, md=md)


def given_intent(monkeypatch, backend, intent):
    monkeypatch.setattr(backend, "intent_from_input", lambda self, inp: intent)


def unpended_qe(monkeypatch):
    """QE's record with its version table un-pended: the build gate as PV-C turns it on (dependency 6)."""
    qe = codes.get("qe")
    caps = qe.capabilities
    monkeypatch.setattr(qe, "_capabilities", dataclasses.replace(
        caps, versions=dataclasses.replace(caps.versions, pending=False)))


def _ab_rows(text, edit):
    """``text`` with ``edit`` applied to the part after the last Mulliken ALPHA-BETA block's header."""
    i = text.rfind("     ALPHA-BETA ELECTRONS\n MULLIKEN POPULATION ANALYSIS")
    assert i > 0
    return text[:i] + edit(text[i:])


# dia_opt.out's last ALPHA-BETA block (lines 929-939) prints both atoms' spin as -0.000; the edited copy gives
# them +1 and -1 (an AFM pair, not on a real output) and the other copy drops atom 2's row
SPIN_ROW_1 = "   1 C    6 -0.000 -0.000 -0.000 -0.000  0.000 -0.000 -0.000 -0.000  0.000\n"
SPIN_ROW_2 = "   2 C    6 -0.000 -0.000 -0.000 -0.000  0.000 -0.000 -0.000 -0.000  0.000\n"


def afm_dia(text):
    return _ab_rows(text, lambda t: t.replace(SPIN_ROW_1, SPIN_ROW_1.replace("6 -0.000", "6  1.000", 1), 1)
                    .replace(SPIN_ROW_2, SPIN_ROW_2.replace("6 -0.000", "6 -1.000", 1), 1))


def one_row_dia(text):
    return _ab_rows(afm_dia(text), lambda t: t.replace(SPIN_ROW_2.replace("6 -0.000", "6 -1.000", 1), "", 1))


def subs_of(v):
    return [(s.part, s.source, s.target, s.step, s.warning) for s in v.substitutions]


# --- (1) the six pairs and the three same-code edges (MIXED §2.1) ---------------------------------

def test_crystal_to_qe_ok_with_the_mesh(tmp_path):
    pytest.importorskip("ase")          # CRYSTAL's kmesh_of and deck reading need ase (crystal/read.py:16)
    # ag2s_sg11_sp.d12: B3LYP-D3 (D3BJ), SHRINK 12 on a primitive cell, so the final (SP) cell is the deck's
    parent = crystal_run(tmp_path, "label_band", "ag2s_sg11_sp")
    v = H.check_handoff(parent, spec("qe", "SP", "HSE06"))
    mesh = codes.get("crystal").kmesh_of(Path(parent.work_dir) / "ag2s_sg11_sp.d12")
    want_mesh, want_notes = map_kmesh(mesh, v.structure.lattice, v.structure.pbc)
    assert (v.status, v.not_carried, v.substitutions) == ("ok", (), ())
    assert v.notes == tuple(want_notes) and v.kmesh == want_mesh and v.kmesh.grid == (12, 12, 12)
    assert (v.intent.method.name, v.intent.method.dispersion) == ("B3LYP", "D3BJ")


def test_qe_to_crystal_ok_without_the_mesh(tmp_path):
    # F04_diamond_relax.pwo:59 "Exchange-correlation= PBE"
    v = H.check_handoff(qe_run(tmp_path, "F04_diamond_relax", "PBE"), spec("crystal", "SP", "HSE06-D3"))
    assert (v.status, v.not_carried, v.kmesh) == ("ok", ("pseudopotentials",), None)
    assert v.notes == (refusal.KMESH_OWN_RULE.format(child="CRYSTAL"),) and KMESH_NOT_CARRIED not in v.notes
    assert banner_lines(v.substitutions) == [] and refusal.BASIS_DROPPED not in banner_lines(v.substitutions)
    assert v.intent.method.name == "PBE"


def test_crystal_to_lammps_geometry_only(tmp_path):
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("lammps", "SP", "UFF4MOF"))
    assert (v.status, v.not_carried, v.substitutions) == ("geometry_only", ("method", "k mesh"), ())
    assert v.intent == intent_of(spec("lammps", "SP", "UFF4MOF"))
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt", edit=afm_dia, tag="_afm"),
                        spec("lammps", "SP", "UFF4MOF"))
    assert v.not_carried == ("method", "k mesh", "magnetic moments")


def test_qe_to_lammps_geometry_only(tmp_path):
    # F04's XML site moments are 4.8e-07 (none); F11_nio_afm_741.pwo:214 "Magnetic moment per site" +-1.38
    v = H.check_handoff(qe_run(tmp_path, "F04_diamond_relax", "PBE"), spec("lammps", "SP", "UFF4MOF"))
    assert (v.status, v.not_carried) == ("geometry_only", ("method", "k mesh"))
    v = H.check_handoff(qe_run(tmp_path, "F11_nio_afm_741", "PBE"), spec("lammps", "SP", "UFF4MOF"))
    assert (v.status, v.not_carried) == ("geometry_only", ("method", "k mesh", "magnetic moments"))


@pytest.mark.parametrize("child", [("crystal", "SP", "HSE06-D3"), ("qe", "SP", "HSE06")])
def test_lammps_to_dft_takes_the_childs_own_intent(tmp_path, child):
    c = spec(*child)
    v = H.check_handoff(lammps_run(tmp_path, "h3-hBN-opt"), c)       # a folded OPT final: no ask
    assert (v.status, v.not_carried, v.asks, v.substitutions) == ("geometry_only", ("method",), (), ())
    assert v.intent == intent_of(c)


def test_same_code_edges_keep_the_childs_intent(tmp_path):
    for parent, child in ((crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("crystal", "SP", "B3LYP-D3")),
                          (qe_run(tmp_path, "F04_diamond_relax", "PBE"), spec("qe", "SP", "PBE")),
                          (lammps_run(tmp_path, "h3-hBN-opt"), spec("lammps", "OPT", "UFF4MOF"))):
        v = H.check_handoff(parent, child)
        assert (v.status, v.intent, v.kmesh, v.substitutions, v.not_carried) == ("ok", intent_of(child), None, (), ())


# --- (2) HSESOL3C -> QE on the real data (QE.md QC1 (a)/(b)) --------------------------------------

HSESOL3C = Intent(method=descriptor("HSESOL3C"), spin_mode="collinear")     # D3BJ-3B, gCP, SOLDEF2MSVP


def _branch_a():
    return ["HSESOL3C becomes its base functional HSEsol in QE",
            "Warning: QE has no D3 parameters for HSEsol: the D3 correction is dropped",
            "Warning: the gCP correction does not cross codes",
            "Warning: basis sets and pseudopotentials never cross codes"]


def test_hsesol3c_to_qe_with_libxc_is_branch_a(monkeypatch, tmp_path):
    unpended_qe(monkeypatch)
    given_intent(monkeypatch, CrystalBackend, HSESOL3C)
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "SP", "HSE06"), ctx=LIBXC)
    assert v.status == "ok" and (v.intent.method.name, v.intent.method.dispersion) == ("HSEsol", None)
    assert banner_lines(v.substitutions) == _branch_a()
    # each line is its template with QE's label; the dispersion line is QE's N3 (qe/capabilities.py:81)
    assert v.substitutions[1].reason == refusal.DISPERSION_LIMIT_DROPPED.format(
        limit=qe_caps.LIMITED.format(name="HSEsol"), family="D3") == qe_caps.N3.format(name="HSEsol")
    assert subs_of(v)[:2] == [("functional", "HSESOL3C", "HSEsol", "base", False),
                              ("dispersion", "D3BJ-3B", None, "dropped", True)]


def test_hsesol3c_to_qe_without_libxc_is_branch_b(monkeypatch, tmp_path):
    unpended_qe(monkeypatch)
    given_intent(monkeypatch, CrystalBackend, HSESOL3C)
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "SP", "HSE06"), ctx=NO_LIBXC)
    assert v.status == "ok" and (v.intent.method.name, v.intent.method.dispersion) == ("HSE06", "D3BJ-3B")
    # the family step carries no warning (core/methods.py, pinned tests/test_core_types.py); QC1 (b)'s "warning"
    # and its prose line differ from the template, which governs (README §6 PX-A-4)
    assert banner_lines(v.substitutions) == [
        refusal.FUNCTIONAL_FAMILY.format(child="QE", source="HSESOL3C", target="HSE06"),
        "Warning: the gCP correction does not cross codes",
        "Warning: basis sets and pseudopotentials never cross codes"]
    assert subs_of(v)[0] == ("functional", "HSESOL3C", "HSE06", "family", False)


def test_hsesol3c_with_the_pending_qe_table_is_branch_a_today(monkeypatch, tmp_path):
    """With QE's built-in (pending) rows, the fallback when its versions.json cannot be read, a site without libxc
    still gets HSEsol from the ladder (dependency 6); the generated table gives branch B (the test above)."""
    assert not codes.get("qe").capabilities.versions.pending
    qe = codes.get("qe")
    monkeypatch.setattr(qe, "_capabilities", dataclasses.replace(qe.capabilities, versions=qe_caps.builtin_versions()))
    given_intent(monkeypatch, CrystalBackend, HSESOL3C)
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "SP", "HSE06"), ctx=NO_LIBXC)
    assert v.intent.method.name == "HSEsol" and banner_lines(v.substitutions) == _branch_a()


# --- (3) the ladder table on real names -----------------------------------------------------------

def _qe_ladder(name, cands, child="QE"):
    return closest_match(descriptor(name), [descriptor(c) for c in cands], H.ladder_data("crystal", "qe"),
                         supported_dispersion=frozenset(qe_caps.DISPERSION), supported_corrections=frozenset(),
                         child=child)


def test_every_name_both_codes_offer_maps_to_itself():
    """X-n1: FUNCTIONAL_EQUIV stays empty; a shared name is matched by the identical step both ways."""
    qe_names = [n for n in qe_caps.offered_functionals() if descriptor(n) is not None]
    crystal_names = set(codes.get("crystal").capabilities.models["dft"].names)
    shared = [n for n in qe_names if n in crystal_names]
    assert {"PBE", "PBESOL", "HSE06", "PBE0", "B3LYP", "HSEsol", "PBESOL0", "SCAN", "r2SCAN", "SCAN0"} <= set(shared)
    for n in shared:
        for pair in (("crystal", "qe"), ("qe", "crystal")):
            m = closest_match(descriptor(n), [descriptor(c) for c in shared], H.ladder_data(*pair),
                              supported_dispersion=frozenset(), supported_corrections=frozenset(), child="X")
            assert (m.step, m.method.name, m.substitutions) == ("identical", n, ()), (n, pair)


def test_ladder_rows_cite_their_descriptions():
    """V2: every HF fraction and family row is what d12_constants' FUNCTIONAL_CATEGORIES descriptions print."""
    import re
    from mace.codes.crystal.d12 import d12_constants
    text = {n: d for cat in d12_constants.FUNCTIONAL_CATEGORIES.values() for n, d in cat["descriptions"].items()}
    for name, pct in H._HF_PERCENT.items():
        got = re.search(r"\((\d+(?:\.\d+)?)% HF\)", text[name])
        assert got and float(got.group(1)) == pct, name
    assert set(H._GLOBAL_HYBRIDS) == {n for n in d12_constants.FUNCTIONAL_CATEGORIES["HYBRID"]["functionals"]
                                      if re.search(r"\(\d+(?:\.\d+)?% HF\)", text[n])}
    assert "screened" in text["HSE06"] and text["HSEsol"] == "HSE for solids"
    for _, row in H._FAMILY_ROWS:
        assert all(descriptor(n) is not None and descriptor(n).rung == descriptor(row[0]).rung for n in row), row


def test_ladder_data_per_pair():
    data = H.ladder_data("crystal", "qe")
    assert (data.base("HSESOL3C"), data.family("HSESOL3C"), data.rung("HSESOL3C")) == ("HSEsol", "HSE", "hybrid")
    assert tuple(data.closeness("HSEsol")) == ("HSEsol", "HSE06")             # CORE §8.1's example
    assert (data.default_for("hybrid"), data.default_for("GGA"), data.default_for("meta-GGA"),
            data.default_for("LDA")) == ("HSE06", "PBE", "SCAN", None)        # contracts/QE.md:329
    assert H.ladder_data("qe", "crystal").default_for("hybrid") == "HSE06"   # decision 43
    for pair in (("crystal", "crystal"), ("crystal", "lammps"), ("lammps", "qe"), ("qe", "qe")):
        assert type(H.ladder_data(*pair)) is H._TableLadder, pair


@pytest.mark.parametrize("source, cands, step, target, template", [
    # the family rows: PBE0-13 (33.33 % HF) is nearer PBE0 and PBESOL0 (25 %) than anything else; B3PW is B3LYP's
    ("PBE0-13", ("HSE06", "PBE0", "B3LYP", "PBE"), "family", "PBE0", "FUNCTIONAL_FAMILY"),
    ("B3PW", ("HSE06", "PBE0", "B3LYP"), "family", "B3LYP", "FUNCTIONAL_FAMILY"),
    # C2's global-hybrid group: mPW1PW91 (25 % HF) -> PBE0 (25 %), not the default HSE06
    ("mPW1PW91", ("HSE06", "PBE0", "B3LYP"), "rung", "PBE0", "FUNCTIONAL_RUNG_CLOSEST"),
    # a range-separated hybrid no group holds: the hybrid default
    ("LC-wPBE", ("HSE06", "PBE0", "B3LYP"), "rung", "HSE06", "FUNCTIONAL_RUNG"),
    # C2's meta-GGA-hybrid group: M06 -> SCAN0 when the build has it
    ("M06", ("HSE06", "PBE0", "SCAN0"), "rung", "SCAN0", "FUNCTIONAL_RUNG_CLOSEST"),
    # B97-3c's base B97 is not in QE: the GGA default
    ("B973C", ("PBE", "PBESOL", "HSE06"), "rung", "PBE", "FUNCTIONAL_RUNG"),
    # LDA has no default (QE.md:329): the closest LDA QE offers
    ("VBH", ("SVWN", "PBE"), "rung", "SVWN", "FUNCTIONAL_RUNG_CLOSEST"),
])
def test_real_ladder_picks(source, cands, step, target, template):
    m = _qe_ladder(source, cands)
    assert (m.step, m.method.name) == (step, target)
    rung = descriptor(source).rung
    want = getattr(refusal, template).format(child="QE", source=source, target=target, rung=rung)
    assert m.substitutions[0].reason == want and not m.substitutions[0].warning


def test_c1_c2_through_check_handoff(monkeypatch, tmp_path):
    """C2 on the real edge: mPW1PW91 -> QE gives PBE0 with the closest-functional line."""
    given_intent(monkeypatch, CrystalBackend, Intent(method=descriptor("mPW1PW91"), spin_mode="collinear"))
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "SP", "HSE06"))
    assert v.intent.method.name == "PBE0" and banner_lines(v.substitutions) == [
        "QE has no mPW1PW91 functional: PBE0, the closest hybrid functional it has, is used instead"]


# --- (4) ruling 5: the dispersion drop and its refuse option --------------------------------------

def test_refuse_instead_of_drop(monkeypatch, tmp_path):
    given_intent(monkeypatch, CrystalBackend, HSESOL3C)
    child = spec("qe", "SP", "HSE06", handoff={"dispersion_drop": "refuse"})
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), child, ctx=LIBXC)
    # QC2: (D3*, HSEsol) is limited, "QE has no D3 parameters for {name}"
    assert v.status == "refused" and [r.reason for r in v.refusals] == ["QE has no D3 parameters for HSEsol"]


def test_a_crystal_child_drops_with_crystals_limit(monkeypatch, tmp_path):
    """X-m3: a QE SCAN + D3(BJ) parent; CRYSTAL runs -D3 only with its D3_FUNCTIONALS, SCAN not among them."""
    reason = codes.get("crystal").capabilities.dispersion_limits[("D3BJ", "SCAN")]
    given_intent(monkeypatch, QEBackend, Intent(method=dataclasses.replace(descriptor("SCAN"), dispersion="D3BJ"),
                                                 spin_mode="collinear"))
    parent = qe_run(tmp_path, "F04_diamond_relax")
    v = H.check_handoff(parent, spec("crystal", "SP", "HSE06-D3"))
    assert v.status == "ok" and (v.intent.method.name, v.intent.method.dispersion) == ("SCAN", None)
    assert banner_lines(v.substitutions) == ["Warning: " + refusal.DISPERSION_LIMIT_DROPPED.format(
        limit=reason, family="D3")]
    assert base.lint_reason(v.substitutions[0].reason) == []
    refused = H.check_handoff(parent, spec("crystal", "SP", "HSE06-D3", handoff={"dispersion_drop": "refuse"}))
    assert [r.reason for r in refused.refusals] == [reason]


# --- (5) C3: a two-component parent runs collinear in QE ------------------------------------------

def test_two_component_parent_runs_collinear(monkeypatch, tmp_path):
    given_intent(monkeypatch, CrystalBackend, Intent(method=descriptor("B3LYP-D3"), spin_mode="2c"))
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "SP", "HSE06"))
    assert v.status == "ok" and v.intent.spin_mode == "collinear"
    assert subs_of(v) == [("spin_mode", "2c", None, "dropped", True)]
    assert banner_lines(v.substitutions) == ["Warning: " + qe_caps.N4]          # N4, qe/capabilities.py:82
    assert v.substitutions[0].reason == refusal.SPIN_MODE_NOT_CARRIED.format(child="QE")


# --- (6) CRYSTAL's Mulliken spins become QE's moments (MIXED §2.6) --------------------------------

def test_mulliken_spins_carried_row_per_atom(tmp_path):
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt", edit=afm_dia), spec("qe", "SP", "HSE06"))
    assert v.status == "ok" and v.structure.magmoms == (1.0, -1.0)            # the edited rows, +1.000 and -1.000
    assert ("magmom_source", "mulliken") in v.structure.provenance


def test_mulliken_rows_not_matching_the_atoms(tmp_path):
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt", edit=one_row_dia),
                        spec("qe", "SP", "HSE06"))
    assert v.structure.magmoms == () and ("magmom_source", "none") in v.structure.provenance
    assert H.MAGMOMS_NOT_READ.format(parent="CRYSTAL", rows=1, atoms=2) in v.notes


def test_no_moments_from_zero_spins_or_no_block(tmp_path):
    # dia_opt.out:929-939 prints -0.000 for both atoms (no spin of 0.01 μB); h2o.out has no ALPHA-BETA block
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "SP", "HSE06"))
    assert v.structure.magmoms == () and ("magmom_source", "none") in v.structure.provenance
    out = DATA / "orbitals" / "scf" / "h2o.out"
    s = codes.get("crystal").final_structure(out)
    assert H._crystal_moments(out, s, "CRYSTAL") == (s, ())


def test_same_code_edge_reads_no_moments(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("a same-code edge read the Mulliken block")
    monkeypatch.setitem(H._PARENT_MAGMOMS, "crystal", boom)
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt", edit=afm_dia),
                        spec("crystal", "SP", "B3LYP-D3"))
    assert v.status == "ok" and v.structure.magmoms == ()


AFM_CORPUS = CORPUS / "SP" / "4LG_FSI_2x2_AA_FSI_opt_sp.out"


@pytest.mark.skipif(not AFM_CORPUS.is_file(), reason="the test/ corpus is not present")
def test_mulliken_spins_of_a_real_spin_split_output():
    # 4LG_FSI_2x2_AA_FSI_opt_sp.out:3229 last ALPHA-BETA block, the CHARGE column of rows 1-9:
    # S 0.063, S 0.048, N -0.649, O -0.133, O -0.100, O -0.132, O -0.022, F -0.031, F -0.045
    s = codes.get("crystal").final_structure(AFM_CORPUS)
    got, notes = H._crystal_moments(AFM_CORPUS, s, "CRYSTAL")
    assert notes == () and got.magmoms == (0.063, 0.048, -0.649, -0.133, -0.1, -0.132, -0.022, -0.031, -0.045)
    assert [n for n in got.numbers] == [16, 16, 7, 8, 8, 8, 8, 9, 9]


# --- (7) the user's method wins (MIXED §2.2a) -----------------------------------------------------

def test_a_method_set_for_the_step_wins(monkeypatch, tmp_path):
    given_intent(monkeypatch, CrystalBackend, Intent(method=descriptor("PBE0"), spin_mode="collinear"))
    parent = crystal_run(tmp_path, "existing_calcs", "dia_opt")
    v = H.check_handoff(parent, spec("qe", "SP", "PBE", method_set=True))
    assert v.status == "ok" and v.intent.method.name == "PBE" and banner_lines(v.substitutions) == []
    assert H.METHOD_SET_FOR_STEP.format(child="QE", name="PBE", source="PBE0") in v.notes
    mapped = H.check_handoff(parent, spec("qe", "SP", "PBE"))
    assert mapped.intent.method.name == "PBE0" and mapped.substitutions == ()     # identical
    assert not any(n.startswith("QE runs ") for n in mapped.notes)


def test_a_dispersion_set_for_the_step_wins(monkeypatch, tmp_path):
    given_intent(monkeypatch, CrystalBackend, Intent(method=descriptor("B3LYP-D3"), spin_mode="collinear"))
    child = CalculationSpec(method=dataclasses.replace(descriptor("B3LYP"), dispersion="D3ZERO"), calc_type="SP",
                            code="qe", settings={"dispersion_set": True})
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), child)
    assert (v.intent.method.name, v.intent.method.dispersion) == ("B3LYP", "D3ZERO")
    assert H.METHOD_SET_FOR_STEP.format(child="QE", name="D3ZERO", source="D3BJ") in v.notes


def test_the_form_shows_the_mapped_functional():
    sel = PartialSelection(code="qe", calc_type="SP")
    m = map_intent(Intent(method=descriptor("PBE0")), parent_code="crystal", child_code="qe",
                   data=H.ladder_data("crystal", "qe"), child_candidates=[descriptor("PBE0"), descriptor("HSE06")],
                   supported_dispersion=frozenset(), supported_corrections=frozenset(), child_label="QE")
    fields = {f["key"]: f["default"] for f in schema.to_form_json(schema.specs_for(sel), sel, mapped=m)["fields"]}
    assert (fields["method.functional"]["value"], fields["method.functional"]["origin"]) == ("PBE0", "parent-mapped")
    rung = map_intent(Intent(method=descriptor("mPW1PW91")), parent_code="crystal", child_code="qe",
                      data=H.ladder_data("crystal", "qe"), child_candidates=[descriptor("PBE0"), descriptor("HSE06")],
                      supported_dispersion=frozenset(), supported_corrections=frozenset(), child_label="QE")
    f = {f["key"]: f["default"] for f in schema.to_form_json(schema.specs_for(sel), sel, mapped=rung)["fields"]}
    assert f["method.functional"]["note"] == rung.substitutions[0].reason


# --- (8) frames and step 5b (ruling 11) -----------------------------------------------------------

def test_the_representative_frame_is_the_default(tmp_path):
    # h5-EC-md-whole: 101 frames, its thermo on every one; frames of a 0D run carry supercell_copies "1 1 1"
    v = H.check_handoff(lammps_run(tmp_path, "h5-EC-md-whole"), spec("crystal", "SP", "HSE06-D3"))
    assert v.status == "geometry_only" and v.asks == () and v.frame.method == "mser5"
    for pair in (("frame_rule", "representative"), ("frame_method", "mser5"), ("supercell_copies", "1 1 1")):
        assert pair in v.structure.provenance


def test_sample_rule_keeps_every_index_and_uses_the_first(tmp_path):
    v = H.check_handoff(lammps_run(tmp_path, "h5-EC-md-whole"), spec("crystal", "SP", "HSE06-D3"),
                        frame=FrameRule("sample", count=3))
    assert len(v.frame.indices) == 3 and ("frame", str(v.frame.indices[0])) in v.structure.provenance


def test_an_md_supercell_asks_use_or_stop(tmp_path):
    # hBN-opt's job.mace.json lammps.supercell [5, 5, 1]: M = 5*5*1 = 25 copies of its 2 input atoms = 50 atoms
    parent = lammps_run(tmp_path, "h5-hBN-md")
    question = "the MD frame is a supercell of 25 copies (50 atoms): run QE on it, or stop"
    v = H.check_handoff(parent, spec("qe", "SP", "HSE06"), frame=LAST)
    assert v.status == "ask" and v.asks == (Ask("md_supercell", question, ("use", "stop"), "stop"),)
    use = H.check_handoff(parent, spec("qe", "SP", "HSE06", handoff={"md_supercell": "use"}), frame=LAST)
    assert use.status == "geometry_only" and use.asks[0].answered == "use"
    assert H.MD_SUPERCELL_USE.format(child="QE", m=25, n=50) in use.notes
    stop = H.check_handoff(parent, spec("qe", "SP", "HSE06", handoff={"md_supercell": "stop"}), frame=LAST)
    assert stop.status == "refused" and [r.reason for r in stop.refusals] == [
        "the MD frame is a supercell of 25 copies and this step was set to stop: no QE run is made"]
    assert (stop.refusals[0].category, stop.refusals[0].code) == ("handoff", "qe")
    md = H.check_handoff(parent, spec("lammps", "MD", "UFF4MOF", md=MDI), frame=LAST)
    assert md.asks == ()                                                        # an MD child is not asked


def test_supercell_ask_follows_the_structure_not_the_kind(monkeypatch, tmp_path):
    folded = H.check_handoff(lammps_run(tmp_path, "h3-hBN-opt"), spec("qe", "SP", "HSE06"))
    assert folded.asks == () and folded.status == "geometry_only"
    # an unfolded final (LK17): the OPT parent's final read as h5-hBN-md's job_final (supercell_copies 5 5 1)
    unfolded = codes.get("lammps").final_structure(Path(lammps_run(tmp_path, "h5-hBN-md").work_dir) / "job.log")
    assert dict(unfolded.provenance)["supercell_copies"] == "5 5 1"
    monkeypatch.setattr(LammpsBackend, "final_structure", lambda self, out: unfolded)
    v = H.check_handoff(lammps_run(tmp_path, "h3-polyacetylene-opt"), spec("qe", "SP", "HSE06"))
    assert v.status == "ask" and [a.id for a in v.asks] == ["md_supercell"]


def test_a_frame_rule_on_a_crystal_parent_is_ignored(tmp_path):
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "SP", "HSE06"), frame=LAST)
    assert v.notes[0] == H.FRAME_IGNORED.format(rule="last") and v.frame is None


# --- (9) step 5c: LAMMPS -> LAMMPS with a user-set parent supercell (LK37, Q-B6 (a)) -----------------

def test_lammps_supercell_ask_on_a_supercell_child(tmp_path):
    parent = lammps_run(tmp_path, "h5-hBN-md", user_supercell=True)
    text = "The parent used a supercell you set (5 5 1); the child's structure is 25 copies already. " \
           "Use the rule for the child's structure, or keep your supercell?"
    v = H.check_handoff(parent, spec("lammps", "MD", "UFF4MOF", md=MDI), frame=LAST)
    assert v.status == "ok" and v.asks == (Ask("lammps_supercell", text, ("rule", "parent"), "rule", "rule"),)
    assert H.LAMMPS_SUPERCELL_RULE.format(child="LAMMPS") in v.notes
    kept = H.check_handoff(parent, spec("lammps", "MD", "UFF4MOF", md=MDI, handoff={"lammps_supercell": "parent"}),
                           frame=LAST)
    assert kept.asks[0].answered == "parent" and H.LAMMPS_SUPERCELL_RULE.format(child="LAMMPS") not in kept.notes


def test_a_folded_child_keeps_the_users_supercell(tmp_path):
    parent = lammps_run(tmp_path, "h3-hBN-opt", user_supercell=True)
    v = H.check_handoff(parent, spec("lammps", "OPT", "UFF4MOF"))
    assert (v.status, v.asks, v.notes) == ("ok", (), ())
    options = H._sidecar_options(parent)
    assert options["lammps.supercell"]["origin"] == "user"
    values, ask = codes.get("lammps").child_parent_values(options, v.structure, None)     # the CLI's rule
    assert ask is None and values["lammps.supercell"] == [5, 5, 1]


def test_a_policy_supercell_is_not_asked(tmp_path):
    v = H.check_handoff(lammps_run(tmp_path, "h5-hBN-md"), spec("lammps", "MD", "UFF4MOF", md=MDI), frame=LAST)
    assert v.asks == () and v.status == "ok"


# --- (10) check_edge, the plan-time twin (MIXED §2.8) ---------------------------------------------

def _same(run, plan):
    for name in ("status", "intent", "kmesh", "substitutions", "not_carried", "asks", "refusals", "inserts", "notes"):
        assert getattr(run, name) == getattr(plan, name), name


def test_check_edge_equals_check_handoff(monkeypatch, tmp_path):
    cases = [(crystal_run(tmp_path, "label_band", "ag2s_sg11_sp"), spec("qe", "SP", "HSE06"), "SP"),
             (qe_run(tmp_path, "F04_diamond_relax", "PBE"), spec("crystal", "FREQ", "HSE06-D3"), "OPT"),
             (crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("lammps", "OPT", "UFF4MOF"), "OPT"),
             (lammps_run(tmp_path, "h3-hBN-opt"), spec("qe", "SP", "HSE06"), "OPT")]
    for parent, child, kind in cases:
        run = H.check_handoff(parent, child)
        b = codes.get(parent.code)
        _, inp = H._run_files(b, parent)
        p_intent = b.intent_from_input(inp) if inp is not None and parent.code != "lammps" else Intent()
        _same(run, H.check_edge(parent.code, kind, child, structure=run.structure, parent_intent=p_intent))


def test_check_edge_propagates_the_intent_along_a_sequence(monkeypatch, tmp_path):
    """CRYSTAL OPT -> QE OPT -> CRYSTAL SP: the QE step's parent intent is the first edge's verdict intent."""
    given_intent(monkeypatch, CrystalBackend, Intent(method=descriptor("PBE0-13"), spin_mode="collinear"))
    first = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "OPT", "HSE06"))
    assert first.intent.method.name == "PBE0"
    given_intent(monkeypatch, QEBackend, first.intent)
    run = H.check_handoff(qe_run(tmp_path, "F04_diamond_relax"), spec("crystal", "SP", "HSE06-D3"))
    plan = H.check_edge("qe", "OPT", spec("crystal", "SP", "HSE06-D3"), structure=run.structure,
                        parent_intent=first.intent)
    assert banner_lines(plan.substitutions) == banner_lines(run.substitutions) and plan.intent == run.intent
    assert plan.intent.method.name == "PBE0"
    assert H.check_edge("qe", "OPT", spec("crystal", "SP", "HSE06-D3")).status == "geometry_only"


def test_plan_time_mesh_without_a_structure_is_left_to_the_run(tmp_path):
    pytest.importorskip("ase")          # CRYSTAL's kmesh_of and deck reading need ase (crystal/read.py:16)
    deck = DATA / "label_band" / "hbn_p1_slab.d12"
    p_intent = codes.get("crystal").intent_from_input(deck)
    assert p_intent.kmesh is not None
    v = H.check_edge("crystal", "OPT", spec("qe", "SP", "HSE06"), parent_intent=p_intent)
    assert v.status == "ok" and v.kmesh is None and v.not_carried == () and KMESH_NOT_CARRIED not in v.notes
    run = H.check_handoff(crystal_run(tmp_path, "label_band", "hbn_p1_slab"), spec("qe", "SP", "HSE06"))
    plan = H.check_edge("crystal", "OPT", spec("qe", "SP", "HSE06"), parent_intent=p_intent, structure=run.structure)
    assert plan.kmesh == run.kmesh and plan.kmesh.grid == (8, 8, 1)


def test_plan_time_md_supercell_ask():
    v = H.check_edge("lammps", "MD", spec("qe", "SP", "HSE06"))
    assert v.status == "ask" and v.asks == (Ask("md_supercell", "the MD frames of LAMMPS are supercells: run QE on "
                                                "such a frame, or stop", ("use", "stop"), "stop"),)
    assert H.check_edge("lammps", "MD", spec("qe", "SP", "HSE06"), answers={"md_supercell": "use"}).status == \
        "geometry_only"
    assert H.check_edge("lammps", "OPT", spec("qe", "SP", "HSE06")).asks == ()   # run time only (X-m4)
    assert H.check_edge("lammps", "MD", spec("lammps", "MD", "UFF4MOF", md=MDI)).asks == ()


def test_plan_time_lammps_supercell_default():
    user = {"lammps.supercell": {"value": [5, 5, 1], "origin": "user", "note": ""}}
    v = H.check_edge("lammps", "MD", spec("lammps", "MD", "UFF4MOF", md=MDI), parent_options=user)
    assert [(a.id, a.answered) for a in v.asks] == [("lammps_supercell", "rule")] and v.status == "ok"
    assert H.LAMMPS_SUPERCELL_RULE.format(child="LAMMPS") in v.notes
    assert H.check_edge("lammps", "OPT", spec("lammps", "OPT", "UFF4MOF"), parent_options=user).asks == ()


# --- (11) the k mesh goes into QE only (MIXED §2.4) -----------------------------------------------

@pytest.mark.parametrize("folder, stem, src, grid, pbc", [
    ("label_band", "hbn_p1_slab", None, (8, 8, 1), (True, True, False)),       # hbn_p1_slab.d12 SHRINK 8 8, 2D
    ("orbitals/scf", "polyyne", {".d12": ".d12.txt"}, (8, 1, 1), (True, False, False)),   # polyyne SHRINK 8, 1D
])
def test_the_mesh_by_periodicity(tmp_path, folder, stem, src, grid, pbc):
    pytest.importorskip("ase")          # CRYSTAL's kmesh_of and deck reading need ase (crystal/read.py:16)
    v = H.check_handoff(crystal_run(tmp_path, folder, stem, src_suffix=src), spec("qe", "SP", "HSE06"))
    assert v.status == "ok" and v.kmesh.grid == grid and v.kmesh.pbc == pbc and v.not_carried == ()
    assert any(n.startswith("k mesh %d×%d×%d copied from the parent" % grid) for n in v.notes)


def test_a_molecule_has_no_mesh_and_qe_takes_it(tmp_path):
    # "we should support whatever QE actually supports" (Marcus Djokic, 2026-11-14): a CRYSTAL molecule's QE
    # follow-up is offered (a Martyna-Tuckerman box, Γ only), with no k mesh carried
    d = tmp_path / "h2o"
    d.mkdir()
    shutil.copy(DATA / "orbitals" / "scf" / "h2o.out", d / "h2o.out")
    v = H.check_handoff(RunHandle("mat1", code="crystal", work_dir=str(d), job_name="h2o"), spec("qe", "SP", "HSE06"))
    assert v.status != "refused" and v.refusals == (), (v.status, [r.reason for r in v.refusals])
    assert v.kmesh is None


# --- (12) the net charge (PQ-CHG; X-m9) -----------------------------------------------------------
# CRYSTAL's reader gives no net charge at the base (read.py intent_from_input: "charge and unpaired electrons stay
# None"; final_structure: 0), so the parent's charge is given here: +1 on the deck's own intent

def _charged(monkeypatch, run):
    deck = Path(run.work_dir) / (run.job_name + ".d12")
    given_intent(monkeypatch, CrystalBackend, dataclasses.replace(CrystalBackend().intent_from_input(deck), charge=1))
    return run


def test_a_charged_3d_parent_keeps_its_charge_in_qe(monkeypatch, tmp_path):
    v = H.check_handoff(_charged(monkeypatch, crystal_run(tmp_path, "label_band", "ag2s_sg11_sp")),
                        spec("qe", "SP", "HSE06"))
    assert v.status == "ok" and v.intent.charge == 1


@pytest.mark.parametrize("folder, stem, src, reason", [
    ("label_band", "hbn_p1_slab", None, qe_caps.R8_2D), ("orbitals/scf", "polyyne", {".d12": ".d12.txt"},
                                                         qe_caps.R8_1D)])
def test_a_charged_low_dimensional_parent_is_refused(monkeypatch, tmp_path, folder, stem, src, reason):
    if stem == "hbn_p1_slab":
        pytest.importorskip("ase")      # its output's structure is read through the deck, which needs ase
    v = H.check_handoff(_charged(monkeypatch, crystal_run(tmp_path, folder, stem, src_suffix=src)),
                        spec("qe", "SP", "HSE06"))
    assert v.status == "refused" and [r.reason for r in v.refusals] == [reason]


def test_a_charged_structure_into_lammps_is_refused(monkeypatch, tmp_path):
    from mace.codes.lammps import capabilities as lammps_caps
    real = CrystalBackend.final_structure
    monkeypatch.setattr(CrystalBackend, "final_structure", lambda self, out: dataclasses.replace(
        real(self, out), charge=1))
    v = H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("lammps", "SP", "UFF4MOF"))
    assert v.status == "refused" and [r.reason for r in v.refusals] == [lammps_caps.RL4]


# --- (13) the answers -----------------------------------------------------------------------------

@pytest.mark.parametrize("handoff", [{"md_supercell": "maybe"}, {"dispersion_drop": "keep"},
                                     {"lammps_supercell": "child"}, {"freq_geometry": "now"}, "use"])
def test_an_unknown_answer_is_a_value_error(tmp_path, handoff):
    with pytest.raises(ValueError):
        H.check_handoff(crystal_run(tmp_path, "existing_calcs", "dia_opt"), spec("qe", "SP", "HSE06", handoff=handoff))
    with pytest.raises(ValueError):
        H.check_edge("crystal", "OPT", spec("qe", "SP", "HSE06"), answers=handoff)


def test_the_freq_geometry_keyword_wins(tmp_path):
    parent = qe_run(tmp_path, "F04_diamond_relax", "PBE")
    child = spec("crystal", "FREQ", "HSE06-D3", handoff={"freq_geometry": "direct", "kmesh": {"ignored": True}})
    assert H.check_handoff(parent, child).asks[0].answered == "direct"
    v = H.check_handoff(parent, child, freq_geometry="reoptimize")
    assert v.asks[0].answered == "reoptimize" and v.inserts == ("OPT@crystal",)


def test_check_edge_rejects_wrong_types():
    for kwargs in ({"structure": "x"}, {"parent_intent": "x"}, {"ctx": "x"}, {"parent_options": "x"}):
        with pytest.raises(ValueError):
            H.check_edge("crystal", "OPT", spec("qe", "SP", "HSE06"), **kwargs)
    with pytest.raises(ValueError):
        H.check_edge("crystal", "", spec("qe", "SP", "HSE06"))


# --- (14) the texts (MIXED §7 verbatim; R-1) ------------------------------------------------------

MIXED_7 = {
    "MD_SUPERCELL_QUESTION": "the MD frame is a supercell of {m} copies ({n} atoms): run {child} on it, or stop",
    "MD_SUPERCELL_QUESTION_PLAN": "the MD frames of {parent} are supercells: run {child} on such a frame, or stop",
    "MD_SUPERCELL_STOP": "the MD frame is a supercell of {m} copies and this step was set to stop: no {child} run is "
                         "made",
    "METHOD_SET_FOR_STEP": "{child} runs {name}, set for this step, instead of the match for the parent's {source}",
    "MAGMOMS_NOT_READ": "the {parent} run's Mulliken spins do not list one row per atom ({rows} rows, {atoms} "
                        "atoms), so no magnetic moments are carried",
    "LAMMPS_SUPERCELL_RULE": "the {child} step uses the supercell rule for its own structure (set "
                             "handoff.lammps_supercell to parent to keep yours)",
}
MIXED_7_CORE = {
    "DISPERSION_LIMIT_DROPPED": "{limit}: the {family} correction is dropped",
    "SPIN_MODE_NOT_CARRIED": "{child} runs this step collinear: the parent's spin-orbit coupling is not carried",
    "KMESH_OWN_RULE": "{child} builds its own k mesh from the structure, so the parent's mesh is not carried",
    "FUNCTIONAL_RUNG_CLOSEST": "{child} has no {source} functional: {target}, the closest {rung} functional it has, "
                               "is used instead",
}
FIELDS = {"m": "25", "n": "50", "child": "QE", "parent": "LAMMPS", "name": "PBE", "source": "PBE0", "rows": "1",
          "atoms": "2", "limit": "QE has no D3 parameters for HSEsol", "family": "D3", "target": "PBE0",
          "rung": "hybrid"}


@pytest.mark.parametrize("name", sorted(MIXED_7) + ["MD_SUPERCELL_USE", "NO_DISPERSION"])
def test_handoff_texts_verbatim_and_r1(name):
    text = getattr(H, name)
    if name in MIXED_7:
        assert text == MIXED_7[name]
    fields = {f for _, f, _, _ in string.Formatter().parse(text) if f}
    assert base.lint_reason(text.format(**{k: FIELDS[k] for k in fields})) == [], name


@pytest.mark.parametrize("name", sorted(MIXED_7_CORE))
def test_core_templates_verbatim(name):
    assert getattr(refusal, name) == MIXED_7_CORE[name] and refusal.TEMPLATES[name] == MIXED_7_CORE[name]


def test_qe_banners_are_the_templates_with_qes_words():
    """E5: QE's N3 and N4 (qe/capabilities.py:81-82) are the core templates formatted with QE's words."""
    assert refusal.DISPERSION_LIMIT_DROPPED.format(limit=qe_caps.LIMITED, family="D3") == qe_caps.N3
    assert refusal.SPIN_MODE_NOT_CARRIED.format(child="QE") == qe_caps.N4


# --- (15), (16) QE-only parents into CRYSTAL ------------------------------------------------------

def test_a_nonlocal_qe_functional_maps_to_crystals_gga_default(monkeypatch, tmp_path):
    """§1.15: vdW-DF2 (QE-only, rung GGA) -> CRYSTAL's GGA default PBE; its nonlocal kernel adds no D3."""
    given_intent(monkeypatch, QEBackend, Intent(method=descriptor("vdW-DF2"), spin_mode="collinear"))
    v = H.check_handoff(qe_run(tmp_path, "F04_diamond_relax"), spec("crystal", "SP", "HSE06-D3"))
    assert v.status == "ok" and (v.intent.method.name, v.intent.method.dispersion) == ("PBE", None)
    assert banner_lines(v.substitutions) == ["CRYSTAL has no vdW-DF2 functional: PBE, its GGA default, is used "
                                             "instead"]


def test_a_ts_dispersion_is_dropped_by_the_ladder(monkeypatch, tmp_path):
    """PQ-B2c's item: TS has no CRYSTAL form, so the ladder drops it (DROPPED), not the limit rule."""
    given_intent(monkeypatch, QEBackend, Intent(method=dataclasses.replace(descriptor("PBE"), dispersion="TS"),
                                                 spin_mode="collinear"))
    v = H.check_handoff(qe_run(tmp_path, "F04_diamond_relax"), spec("crystal", "SP", "HSE06-D3"))
    assert banner_lines(v.substitutions) == ["Warning: " + refusal.DROPPED.format(what="the TS dispersion")]
    assert v.intent.method.dispersion is None
