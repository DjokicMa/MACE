"""Which version of each code a site runs (PV-A; CODES §15, CORE §10.1, decision 50, B12 "a").

1. ordering: each code's ``version_key`` (LAMMPS dates in calendar order, an update above its release);
2. CRYSTAL detection on real banners (every committed CRYSTAL output, the corpus cases), the CRYSTAL14 rule on an
   edited copy (no CRYSTAL14 output exists, ``phases/PV.md:4``) and on module names;
3. QE and LAMMPS through ``versions.code_version`` (banner > binary > module);
4. each reference equals what detection returns for the reference build's own output;
5. ``parse_help`` on the real ``lmp -h`` of HPCC's reference build (``tests/data/code_versions``);
6. the refusal and note strings on the generated tables, and no verdict on the built-in (pending) rows;
7. the ``mace site check`` item through ``mace_cli`` with the fake SLURM, no module system and a stub ``lmp``;
8. the readers of the stored record (``stored``, ``offer_context``, ``mace codes``);
9. imports.

Every expected string names its source: the committed output's line, the fixture's line, the template in
``mace/core/refusal.py`` or ``mace/codes/base.py``, the CRYSTAL23 manual, or the calendar.
"""
import dataclasses
import json
import lzma
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_site_check import ITEMS, SINFO
from test_site_generic_cluster import ASSOC_MGR, OTHER_HOST, PARTITIONS
from test_site_jobscript import _env, _mace

DATA = REPO_ROOT / "tests" / "data"
LMP_H = DATA / "code_versions" / "lmp_h_2Aug2023_update2.txt"
C23 = DATA / "charged_runs" / "li_fsi_ec_neutral.out"       # :23-24 "CRYSTAL23", "public : 1.0.1 - October 2022"
C17 = REPO_ROOT / "examples/suite/2-dense-3d/C1-RCSR-bcu-f/TRANSPORT/bcu-f_transport.out"   # :10-11, CRYSTAL17 1.0.2
PL_HP1 = DATA / "lammps" / "h2-EC-sp" / "job.log"            # :1 "LAMMPS (2 Aug 2023 - Update 2)"
LMP_MODULE = "LAMMPS/2Aug2023_update2-foss-2023a-kokkos"     # mace/codes/lammps/runtime.py:34
LMP_GPU_MODULE = "LAMMPS/2Aug2023_update2-foss-2023a-kokkos-CUDA-12.1.1"   # runtime.py:35
QE_MODULE = "QuantumESPRESSO/7.4.1-foss-2023b"               # mace/codes/qe/runtime.py:31
CORPUS = REPO_ROOT / "test"


def _versions():
    from mace.codes import versions
    return versions


def _backend(name):
    from mace import codes
    return codes.get(name)


def _read(path):
    if str(path).endswith(".xz"):
        with lzma.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _qe_banner(tag):
    return _read(DATA / "qe" / ("F01_banner_%s" % tag) / ("F01_banner_%s.pwo" % tag))


# ---------------------------------------------------------------- 1. ordering
def test_lammps_dates_sort_in_calendar_order():
    """CODES §15: a LAMMPS version is a date, ``(year, month, day[, update])``; an update sorts above its
    release, so 15Jun2023 sorts below 2Aug2023 (decision 50's former floor)."""
    key = _backend("lammps").version_key
    order = ["28Mar2023", "15Jun2023", "2Aug2023", "2Aug2023_update2", "7Feb2024"]
    assert sorted(order, key=key) == order
    assert [key(v) for v in order] == [(2023, 3, 28), (2023, 6, 15), (2023, 8, 2), (2023, 8, 2, 2), (2024, 2, 7)]
    assert key("15Jun2023") < key("2Aug2023")


def test_crystal_and_qe_versions_sort_by_their_integers():
    """``dotted_version_key``: the integers in order (``mace/core/run.py``)."""
    ck, qk = _backend("crystal").version_key, _backend("qe").version_key
    crystal = ["14", "17 v1.0.2", "23", "23 v1.0.1"]
    assert sorted(crystal, key=ck) == crystal
    assert [ck(v) for v in crystal] == [(14,), (17, 1, 0, 2), (23,), (23, 1, 0, 1)]
    qe = ["7.2", "7.3", "7.3.1", "7.4.1"]
    assert sorted(qe, key=qk) == qe


# ---------------------------------------------------------------- 2. CRYSTAL detection
_FRAMED_MAJOR = re.compile(r"^ *\* +CRYSTAL(\d{2}) +\* *$", re.M)
_FRAMED_RELEASE = re.compile(r"^ *\* +public : (\d+(?:\.\d+)+) - [^*]*\* *$", re.M)


def _committed_crystal_outputs():
    """Every committed ``*.out`` / ``*.out.xz`` under tests/data and examples (``git ls-files``)."""
    r = subprocess.run(["git", "ls-files", "tests/data", "examples"], cwd=REPO_ROOT, capture_output=True, text=True)
    names = r.stdout.splitlines() if r.returncode == 0 else []
    return sorted(n for n in names if n.endswith((".out", ".out.xz")))


def _expected_from_frame(text):
    """The version the two ``*``-framed banner lines state, built here, not by ``run_info.crystal_version``."""
    head = text[:400_000]
    major, release = _FRAMED_MAJOR.search(head), _FRAMED_RELEASE.search(head)
    if major is None:
        return None
    return major.group(1) + (" v" + release.group(1) if release else "")


def test_the_committed_outputs_are_listed():
    """132 committed CRYSTAL outputs at the W20 base (``git ls-files``; PV-A §2 (2), §5.7), and 5 since:
    tests/data/handoff_structures/nio_afm_scf_start.out and nio_afm_testgeom.out (PX-B's NiO decks, run by
    CRYSTAL23), tests/data/cry_kw1/crystal23/gate_ii_dia3_fulloptg.out (CRY-KW1's gate (ii) run),
    tests/data/handoff_structures/mgo_doping.out (the DOPING single point CRYSTAL23 ran for chargespin, see its
    README) and tests/data/mixed/smoke-water/water_sp.out.xz (the CRYSTAL23 single point of the mixed-code chain
    run on a development node, see its README); then PV-B's 18 CRYSTAL17 outputs of the example suite's decks under
    tests/data/crystal17/ (CRYSTAL17 v1.0.2 by their banners, see its README): diamond's BAND, CHARGE+POTENTIAL,
    CPHF, DOSS, ELASTIC, EOS, FREQ, OPT, ORBITALS, PHONON_BAND, PHONON_DOS, QHA, SP and TRANSPORT, and the SP of SOD,
    hBN, polyacetylene and EC; then 4 COOP/COHP properties runs of CRYSTAL23,
    tests/data/cry_prop/{diamond,hBN,polyacetylene,EC}_coop.out (trimmed, see its MANIFEST.json), and the
    difference density's two runs there, diamond_charge.out and diamond_charge_pato.out; then the example suite's
    7 runs of them: <m>/COOP/<m>_coop.out of diamond, hBN and polyacetylene and
    <m>/CHARGE+POTENTIAL/<m>_charge_pato.out of diamond, hBN, polyacetylene and EC; then 5 POTM properties runs of
    CRYSTAL23, tests/data/cry_prop/{diamond,hBN,polyacetylene,EC}_potential.out and diamond_potential_ider1.out; then 10
    XFAC runs there: {diamond,hBN,polyacetylene,EC}_xfac.out, diamond_xfac_{list,primitive,pato,a2end}.out and the two
    XRDSPEC runs diamond_xfac_xrdspec.out.xz and diamond_closed_xfac_xrdspec.out.xz; then the example suite's 7 runs of
    them: <m>/XFAC/<m>_xfac.out of diamond, hBN and polyacetylene and <m>/CHARGE+POTENTIAL/<m>_potential.out of the four;
    then 5 spontaneous-polarization runs there: KNbO3_l0_sp.out.xz, KNbO3_l1_sp.out.xz (the SCFs) and
    KNbO3_l1_spolbp{,_ref,_pol}.out; then the example suite's 25 SPOLBP runs: each of the five SPOLBP cells (the
    four full-coverage entries and KNbO3) holds two SCFs and three properties runs; then FIX-P456b's 6 corpus outputs,
    compressed, in tests/data/fix_p456b/ (their sources in tests/test_fix_p456b_freq.py and test_fix_p456b_symop.py);
    then FIX2-P456b's 5 corpus outputs of CRYSTAL23 v1.0.1, compressed, in tests/data/fix2_p456b/ (F456-202's
    --preserve-symmetry cases: dia_supercell222_freq, Ti6O11_C2m_opt, T7_Pm-3_sp, T137_Fm-3_sp and Ag2S_P21m_sp,
    each byte-identical to the corpus file tests/test_fix2_p456b_symop.py names); then FIX2-P456b's 2 ROHF O2
    runs of CRYSTAL23 v1.0.1, tests/data/fix2_p456b/rohf_o2.out.xz and rohf_o2_atomspin.out.xz (F456-201's
    parents, see tests/listed_fix2_p456b.py); then UXR2-b's 3 plain CPHF runs of CRYSTAL23 v1.0.1,
    tests/data/uxr2_cphf/{hbn,mgo_tet,mgo_ort}_cphf.out (bulk hBN and two strained MgO cells, see its README); then the
    magnetic studies' 16 runs: the example suite's 5 under <m>/MAGNETIC/<m>/<ordering>/ (NiO's AFM-1, AFM-2 and FM,
    CrI3's AFM-1 and FM), tests/data/mag_golden/crystal/starts/NiO_{AFM-1,AFM-2,FM,default}.out (four starts) and
    the 7 CrI3 runs in tests/data/magnetic_runs/ (cri3_*: its HSEsol-3c and PBEsol0-3c runs); then the strain fit's
    10 runs in tests/data/strain_dim/: hBN and polyacetylene at five strains each (see its SOURCES.txt); then 2 runs in
    tests/data/phonopy/diamond_ph/: diamond's OPT and one displaced supercell of its phonopy set; then
    SAME-METHOD's 16 CRYSTAL23 runs of N2 and CO2, tests/data/same_method, see its README."""
    assert len(_committed_crystal_outputs()) == 280


@pytest.mark.parametrize("name", _committed_crystal_outputs())
def test_every_committed_output_gives_its_own_banner(name):
    text = _read(REPO_ROOT / name)
    assert _backend("crystal").detect_version(text) == _expected_from_frame(text)


def test_the_two_reference_banners():
    crystal = _backend("crystal")
    assert crystal.detect_version(_read(C23)) == "23 v1.0.1"     # li_fsi_ec_neutral.out:23-24
    assert crystal.detect_version(_read(C17)) == "17 v1.0.2"     # bcu-f_transport.out:10-11 (a properties run)


@pytest.mark.parametrize("rel,lines,expected", [
    ("OPT/1_dia_opt_BULK_OPTGEOM.out", (5, 6), "17 v1.0.2"),
    ("OPT/1_dia_opt_rev1.out", (49, 50), "23 v1.0.1"),
    ("TRANSPORT/C1-RCSR-ana_optimized_TRANSPORT.out", (16, 17), "17 v1.0.2"),
])
def test_corpus_banners(rel, lines, expected):
    path = CORPUS / rel
    if not path.is_file():
        pytest.skip("the read-only corpus test/ is not here (%s)" % rel)
    text = _read(path)
    framed = text.splitlines()[lines[0] - 1:lines[1]]
    assert "CRYSTAL" + expected[:2] in framed[0] and "public : " + expected[4:] in framed[1]
    assert _backend("crystal").detect_version(text) == expected


def test_crystal14_on_an_edited_copy():
    """Not on a real output (no CRYSTAL14 output exists, ``phases/PV.md:4``): bcu-f_transport.out with line 10
    edited from "CRYSTAL17" to "CRYSTAL14" and line 11 (the release line) removed."""
    lines = _read(C17).splitlines(True)
    assert "CRYSTAL17" in lines[9] and "public : 1.0.2" in lines[10]
    edited = lines[:9] + [lines[9].replace("CRYSTAL17", "CRYSTAL14")] + lines[11:]
    assert _backend("crystal").detect_version("".join(edited)) == "14"


@pytest.mark.parametrize("module,expected,build", [
    ("CRYSTAL/23-intel-2023a", "23", None),                      # tests/test_site_modules.py:65
    ("CRYSTAL/17-intel-2023a-1.0.2", "17 v1.0.2", None),         # PV_CRYSTAL17.md:18
    ("CRYSTAL/17-MPP-intel-2023a-1.0.2", "17 v1.0.2", "MPP"),    # PV_CRYSTAL17.md:19
])
def test_crystal_module_names(module, expected, build):
    from mace.codes.crystal import backend
    assert _backend("crystal").detect_version(module) == expected
    assert backend.build_of(module) == build


def test_the_banner_wins_over_a_module_name_and_nothing_parses_to_none():
    crystal = _backend("crystal")
    assert crystal.detect_version("module load CRYSTAL/17-intel-2023a-1.0.2\n" + _read(C23)) == "23 v1.0.1"
    assert crystal.detect_version("x") is None
    assert crystal.detect_version("xCRYSTAL/23-intel-2023a") is None


# ---------------------------------------------------------------- 3. QE and LAMMPS through code_version
@pytest.mark.parametrize("tag,expected", [("72", "7.2"), ("73", "7.3"), ("731", "7.3.1"), ("741", "7.4.1")])
def test_qe_banners(tag, expected):
    """F01_banner_<tag>.pwo:2 "Program PWSCF v.<version> starts on ..." (F01_banner_72.pwo:2: "v.7.2")."""
    v = _versions().code_version("qe", output_text=_qe_banner(tag))
    assert (v.code, v.version, v.source) == ("qe", expected, "banner")


def test_qe_module_alone():
    v = _versions().code_version("qe", module=QE_MODULE)
    assert (v.version, v.source, v.module) == ("7.4.1", "module", QE_MODULE)


def test_lammps_banner_binary_and_module():
    V = _versions()
    banner = V.code_version("lammps", output_text=_read(PL_HP1))
    assert (banner.version, banner.source) == ("2Aug2023_update2", "banner")
    binary = V.code_version("lammps", help_text=_read(LMP_H))
    assert (binary.version, binary.source, binary.build) == ("2Aug2023_update2", "binary", "kokkos")
    cpu = V.code_version("lammps", module=LMP_MODULE)
    assert (cpu.version, cpu.source, cpu.build) == ("2Aug2023_update2", "module", "kokkos")
    assert V.code_version("lammps", module=LMP_GPU_MODULE).build == "kokkos-cuda"
    both = V.code_version("lammps", output_text=_read(PL_HP1), module=LMP_MODULE)
    assert (both.source, both.module) == ("banner", LMP_MODULE)
    none = V.code_version("lammps", output_text="no banner here")
    assert (none.version, none.source) == (None, "unknown")


# ---------------------------------------------------------------- 4. references
def test_each_reference_is_what_detection_returns_for_the_reference_build():
    from mace.codes.base import lint_reason, validate_capabilities
    V = _versions()
    outputs = {"crystal": _read(C23), "qe": _qe_banner("741"), "lammps": _read(PL_HP1)}
    for code, text in outputs.items():
        backend = _backend(code)
        t = backend.capabilities.versions
        assert t.reference == V.code_version(code, output_text=text).version, code
        assert t.floor is None and t.pending is False, code
        validate_capabilities(backend.capabilities, backend)
        for fid, f in t.features.items():             # a generated row of a check that read the same has no note
            assert not f.note or lint_reason(f.note) == [], (code, fid, f.note)


def test_the_crystal_table():
    """The CRYSTAL23 manual sets these in bold italics, "new with respect to CRYSTAL17" (PDF pp. 11-12):
    two-component SOC and the revised composites for solids (HFsol-3c, PBEsol0-3c, HSEsol-3c); the molecular
    3c composites are roman (not new) and get no row. Table spellings: ``THREE_C_FUNCTIONALS``."""
    from mace.codes.crystal import backend
    t = backend._builtin_versions()
    assert set(t.features) == {"spin_mode:2c", "method:HFSOL3C", "method:PBESOL03C", "method:HSESOL3C"}
    assert {(f.min_version, f.status) for f in t.features.values()} == {("23", "untested")}
    live = _backend("crystal").capabilities.versions.features      # the generated table keeps the four rows
    assert {(fid, live[fid].min_version, live[fid].status) for fid in t.features} == {
        (fid, "23", "untested") for fid in t.features}
    functionals = _backend("crystal").capabilities.functionals
    assert {"HFSOL3C", "PBESOL03C", "HSESOL3C"} <= set(functionals)


# ---------------------------------------------------------------- 5. lmp -h
def _help():
    from mace.codes.lammps import capabilities
    return capabilities.parse_help(_read(LMP_H))


def _golden_styles():
    """Every style the UFF writer uses, from PL-B's golden inputs (``tests/data/lammps/golden_inputs/*/job.lmp``)."""
    kinds = {"atom_style": "atom", "pair_style": "pair", "bond_style": "bond", "angle_style": "angle",
             "dihedral_style": "dihedral", "improper_style": "improper", "min_style": "minimize"}
    out = set()
    for f in sorted((DATA / "lammps" / "golden_inputs").glob("*/job.lmp")):
        for line in f.read_text().splitlines():
            tok = line.split()
            if not tok:
                continue
            if tok[0] in kinds:
                names = tok[2:] if tok[1] == "hybrid" else tok[1:2]
                out.update("%s:%s" % (kinds[tok[0]], n) for n in names if not re.match(r"^[-\d.]", n))
            elif tok[0] == "fix":
                out.add("fix:%s" % tok[3])
    return out


def test_parse_help_on_the_real_lmp_h():
    info = _help()
    lines = _read(LMP_H).splitlines()
    # line 2 (line 1 is empty): "... Simulator - 2 Aug 2023 - Update 2"; line 39 "KOKKOS package API: OpenMP"
    assert lines[0] == "" and lines[1].endswith("2 Aug 2023 - Update 2")
    assert info.version == "2Aug2023_update2" == _backend("lammps").detect_version(_read(PL_HP1))
    assert lines[38] == "KOKKOS package API: OpenMP" and info.build == "kokkos"
    pkgs = {f for f in info.features if f.startswith("pkg:")}
    assert len(pkgs) == 85              # lines 72-79: 12 + 8 + 8 + 10 + 12 + 11 + 12 + 12
    assert {"pkg:MOLECULE", "pkg:EXTRA-MOLECULE", "pkg:KOKKOS", "pkg:KSPACE", "pkg:OPENMP"} <= pkgs
    # PQ_H0_REPORT.md:371
    assert {"pair:lj/charmm/coul/charmm", "pair:lj/charmm/coul/charmm/kk", "bond:harmonic", "angle:fourier",
            "angle:cosine/periodic", "angle:hybrid", "dihedral:harmonic", "improper:fourier", "fix:langevin",
            "fix:nvt", "fix:box/relax"} <= info.features
    used = _golden_styles()
    assert {"atom:full", "pair:lj/charmm/coul/charmm", "angle:cosine/periodic", "fix:nve", "minimize:cg"} <= used
    assert used <= info.features, sorted(used - info.features)
    # the colon-less headers "* Fix styles" (:307) and "* Command styles" (:443)
    assert lines[306] == "* Fix styles" and lines[442] == "* Command styles"
    assert any(f.startswith("fix:") for f in info.features) and "command:run" in info.features
    assert "cuda" not in info.features
    from mace.codes.lammps import capabilities
    assert capabilities.UFF_PACKAGES <= info.features


def test_parse_help_on_edited_copies():
    """Not on a real output: line 39 edited to "KOKKOS package API: CUDA"; EXTRA-MOLECULE removed from line 75."""
    from mace.codes.lammps import capabilities
    lines = _read(LMP_H).splitlines(True)
    cuda = list(lines)
    cuda[38] = cuda[38].replace("OpenMP", "CUDA")
    info = capabilities.parse_help("".join(cuda))
    assert info.build == "kokkos-cuda" and "cuda" in info.features
    assert "EXTRA-MOLECULE" in lines[74]
    no_extra = list(lines)
    no_extra[74] = no_extra[74].replace("EXTRA-MOLECULE ", "")
    assert "pkg:EXTRA-MOLECULE" not in capabilities.parse_help("".join(no_extra)).features
    assert capabilities.parse_help("") == (None, None, frozenset())
    assert capabilities.build_of(LMP_MODULE) == "kokkos" and capabilities.build_of(LMP_GPU_MODULE) == "kokkos-cuda"
    assert capabilities.build_of(None, help_text="".join(cuda)) == "kokkos-cuda"


def _no_extra_molecule():
    from mace.codes.lammps import capabilities
    lines = _read(LMP_H).splitlines(True)
    lines[74] = lines[74].replace("EXTRA-MOLECULE ", "")
    return capabilities.parse_help("".join(lines)).features


# ---------------------------------------------------------------- 6. refusal strings name versions
def _written(monkeypatch, name):
    """The real record: its table is the generated one (``pending=False``)."""
    backend = _backend(name)
    assert backend.capabilities.versions.pending is False
    return backend


def _builtin(monkeypatch, name):
    """The record with the code's built-in (pending) rows, the fallback when its ``versions.json`` is unreadable."""
    from mace.codes.crystal import backend as crystal_backend
    from mace.codes.lammps import capabilities as lammps_caps
    from mace.codes.qe import capabilities as qe_caps
    fallback = {"crystal": crystal_backend._builtin_versions, "qe": qe_caps.builtin_versions,
                "lammps": lammps_caps.builtin_versions}[name]
    backend = _backend(name)
    monkeypatch.setattr(backend, "_capabilities", dataclasses.replace(backend.capabilities, versions=fallback()))
    return backend


def _verdict(sel, ctx):
    from mace.codes import base
    refusals, notes, _ = base.evaluate(sel, ctx)
    return (refusals[0][1].reason if refusals else None), notes


_C2C = dict(code="crystal", calc_type="SP", method="B3LYP", dimensionality=3)
_CSOL = dict(code="crystal", calc_type="SP", method="HSESOL3C", dimensionality=3)
_LUFF = dict(code="lammps", calc_type="SP", method="UFF", dimensionality=3)


def _cases():
    from mace.core.selection import OfferContext, PartialSelection
    full = _help().features
    return [
        (PartialSelection(**_C2C), OfferContext(spin_mode="2c", versions={"crystal": "23 v1.0.1"}), None, None),
        # mace/core/refusal.py:31 NEEDS_VERSION with what = base._what("spin_mode", "2c")
        # the note before the refusal: SP is checked on CRYSTAL 17 (tests/data/crystal17/VERDICTS.json, its SP row)
        (PartialSelection(**_C2C), OfferContext(spin_mode="2c", versions={"crystal": "17 v1.0.2"}),
         "the 2c spin mode needs CRYSTAL 23; this site runs CRYSTAL 17 v1.0.2",
         "SP on CRYSTAL 17 v1.0.2 is checked (MACE validates it on CRYSTAL 23 v1.0.1)"),
        (PartialSelection(**_CSOL), OfferContext(versions={"crystal": "17 v1.0.2"}),
         "HSESOL3C needs CRYSTAL 23; this site runs CRYSTAL 17 v1.0.2",
         "SP on CRYSTAL 17 v1.0.2 is checked (MACE validates it on CRYSTAL 23 v1.0.1)"),
        # a module-only "23" is not the reference build, but the 2c mode is validated from 23 on: four committed
        # TWO-COMPONENT SCF outputs of CRYSTAL23 v1.0.1 (tests/data/hpcc_116/soc/{Bi,CsPbI3,HgTe}_soc.out,
        # tests/data/orbitals/scf/hi2c.out; manual_rows.json c23-run-2c), so no note
        (PartialSelection(**_C2C), OfferContext(spin_mode="2c", versions={"crystal": "23"}), None, None),
        (PartialSelection(**_LUFF), OfferContext(include_hidden=True, versions={"lammps": "2Aug2023_update2"},
                                                 site_features={"lammps": full}), None, None),
        # mace/core/refusal.py:32 NEEDS_BUILD (lammps.capabilities.needs_build)
        (PartialSelection(**_LUFF), OfferContext(include_hidden=True, versions={"lammps": "2Aug2023_update2"},
                                                 site_features={"lammps": _no_extra_molecule()}),
         "UFF needs a LAMMPS build with pkg:EXTRA-MOLECULE", None),
        # mace/codes/base.py:82 NOTE_REFERENCE_ASSUMED
        (PartialSelection(**_LUFF), OfferContext(include_hidden=True), None,
         "the installed LAMMPS version is unknown: MACE assumes the reference LAMMPS 2Aug2023_update2"),
    ]


_VERSION_NOTE = re.compile(r"MACE validates it on|MACE assumes the reference")


@pytest.mark.parametrize("i", range(7))
def test_written_tables_name_the_versions(monkeypatch, i):
    _written(monkeypatch, "crystal")
    _written(monkeypatch, "lammps")
    sel, ctx, refusal, note = _cases()[i]
    got, notes = _verdict(sel, ctx)
    assert got == refusal
    assert [n for n in notes if _VERSION_NOTE.search(n)] == ([note] if note else [])
    from mace.codes.lammps import capabilities
    if refusal and "build" in refusal:
        assert refusal == capabilities.needs_build("UFF", "pkg:EXTRA-MOLECULE")
    for text in filter(None, (refusal, note)):
        assert len(text) <= 91


@pytest.mark.parametrize("i", range(7))
def test_pending_tables_change_no_verdict(monkeypatch, i):
    """The built-in rows (pending, the fallback) change no verdict: every case is an Offer without a version note."""
    _builtin(monkeypatch, "crystal")
    _builtin(monkeypatch, "lammps")
    sel, ctx, _, _ = _cases()[i]
    got, notes = _verdict(sel, ctx)
    assert got is None and not [n for n in notes if _VERSION_NOTE.search(n)]


# ---------------------------------------------------------------- 7. the hook through mace_cli
def _stub_lmp(bin_dir, calls, body):
    bin_dir.mkdir(parents=True, exist_ok=True)
    p = bin_dir / "lmp"
    p.write_text('#!/bin/sh\necho "$@" >> "%s"\n%s\n' % (calls, body))
    p.chmod(0o755)


def _hook_env(tmp, stub="fixture"):
    """The fake SLURM, no module system (the module markers and function removed, no profile scripts), a site
    file of this test, and (``stub``) an ``lmp`` first on PATH that prints the real ``lmp -h`` text; every
    other ``lmp`` is taken off PATH, so no real LAMMPS runs on any machine."""
    fake = FakeSlurm(tmp / "fs", {"assoc": ["grp_x", "grp_y"], "default_account": "grp_x", "partitions": PARTITIONS,
                                  "assoc_mgr": ASSOC_MGR})
    fake.update(sinfo=SINFO)
    bin_dir, calls = tmp / "stubs", tmp / "lmp_calls.log"
    if stub == "fixture":
        _stub_lmp(bin_dir, calls, 'exec cat "%s"' % LMP_H)
    elif stub == "sleep":
        _stub_lmp(bin_dir, calls, "exec sleep 5")
    path = [p for p in fake.env["PATH"].split(os.pathsep) if p and not os.access(os.path.join(p, "lmp"), os.X_OK)]
    conf = tmp / "site" / "site.toml"
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text('[slurm]\naccount = "grp_x"\n')
    env = _env(tmp, PATH=os.pathsep.join([str(bin_dir)] + path), FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
               FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"], MACE_HOSTNAME=OTHER_HOST, MACE_SITE_CONFIG=str(conf))
    for k in [k for k in env if k.startswith("BASH_FUNC_module")]:
        del env[k]
    env.pop("MACE_VERSION_PROBE", None)          # the probe on (test_site_jobscript._env turns it off)
    return env, conf, calls


def _case(tmp, case):
    """One ``mace site check --json`` run; returns (process, report, its TMPDIR, record path, lmp calls file)."""
    env, conf, calls = _hook_env(tmp, stub={"no_stub": None, "timeout": "sleep"}.get(case, "fixture"))
    if case == "probe_off":
        env["MACE_VERSION_PROBE"] = "0"
    elif case == "timeout":
        env["MACE_VERSION_PROBE_TIMEOUT"] = "1"
    elif case == "bad_timeout":
        env["MACE_VERSION_PROBE_TIMEOUT"] = "soon"
    elif case == "missing":
        conf.write_text('[slurm]\naccount = "grp_x"\n[lammps]\nlmp = "%s"\n' % (tmp / "missing"))
    elif case == "none":
        env["MACE_SITE_CONFIG"] = "none"
        env["MACE_SLURM_ACCOUNT"] = "grp_x"
    elif case == "pinned":
        (conf.parent / "site_detected.json").write_text(json.dumps(
            {"schema": "mace.site_detected/1", "codes": {}, "pinned": {"lammps": "7Feb2024", "crystal": "23 v1.0.1"}},
            indent=1))
    tmpdir = tmp / "checktmp"
    tmpdir.mkdir(exist_ok=True)
    env["TMPDIR"] = str(tmpdir)
    r = _mace(tmp, env, "site", "check", "--json")
    return r, json.loads(r.stdout), tmpdir, conf.parent / "site_detected.json", calls


def _exit_of(items):
    st = [i["status"] for i in items]
    return 2 if "fail" in st else 1 if "warn" in st else 0


def _item(rep):
    return next(i for i in rep["items"] if i["item"] == "Code versions")


def _unchanged_exit(r, rep):
    """The exit code the same run had at the W20 base (the item is ok or skip, so the other items decide)."""
    assert r.returncode == rep["exit"] == _exit_of([i for i in rep["items"] if i["item"] != "Code versions"])


def test_the_item_stores_lammps_from_lmp_h(tmp_path):
    r, rep, tmpdir, record, calls = _case(tmp_path, "stub")
    names = [i["item"] for i in rep["items"]]
    assert names == ITEMS and names[names.index("CRYSTAL") + 1] == "Code versions"     # after CRYSTAL
    item = _item(rep)
    assert item["status"] == "ok", item
    assert "LAMMPS 2Aug2023_update2 (binary), 85 packages, " in item["detail"]
    assert "stored in %s" % record in item["detail"]
    data = json.loads(record.read_text())
    assert data["schema"] == "mace.site_detected/1" and data["pinned"] == {}
    entry = data["codes"]["lammps"]
    assert (entry["version"], entry["source"], entry["module"], entry["build"]) == \
        ("2Aug2023_update2", "binary", None, "kokkos")
    assert set(entry["features"]) == _help().features and entry["features"] == sorted(entry["features"])
    assert set(data["codes"]) == {"lammps"}
    assert calls.read_text().split() == ["-h"]
    assert list(tmpdir.iterdir()) == []
    _unchanged_exit(r, rep)


def test_nothing_found_is_a_skip_and_built_in_modules_are_no_detection(tmp_path):
    r, rep, tmpdir, record, calls = _case(tmp_path, "no_stub")
    item = _item(rep)
    assert item["status"] == "skip", item
    V = _versions()
    assert item["detail"].startswith("CRYSTAL: %s; QE: %s; LAMMPS: " % (V.NO_MODULE_SYSTEM, V.NO_MODULE_SYSTEM))
    assert json.loads(record.read_text())["codes"] == {}          # no qe, no crystal: built-in names are not the site's
    assert list(tmpdir.iterdir()) == []
    _unchanged_exit(r, rep)


def test_the_probe_can_be_turned_off(tmp_path):
    r, rep, tmpdir, record, calls = _case(tmp_path, "probe_off")
    assert _item(rep)["status"] == "skip" and not calls.exists()
    _unchanged_exit(r, rep)


def test_a_probe_that_hangs_is_stopped_at_the_timeout(tmp_path):
    r, rep, tmpdir, record, calls = _case(tmp_path, "timeout")
    item = _item(rep)
    assert item["status"] == "skip" and "lmp -h gave no answer in 1 s" in item["detail"], item
    assert list(tmpdir.iterdir()) == []
    _unchanged_exit(r, rep)


def test_a_timeout_that_is_not_a_number_takes_the_default(tmp_path):
    r, rep, tmpdir, record, calls = _case(tmp_path, "bad_timeout")
    item = _item(rep)
    assert item["status"] == "ok"
    assert item["detail"].count("MACE_VERSION_PROBE_TIMEOUT=soon is not a number of seconds: 60 s used") == 1
    _unchanged_exit(r, rep)


def test_a_code_the_site_file_names_but_cannot_be_found_warns(tmp_path):
    r, rep, tmpdir, record, calls = _case(tmp_path, "missing")
    item = _item(rep)
    assert item["status"] == "warn" and "[lammps] lmp" in item["fix"], item
    assert not calls.exists() and r.returncode == rep["exit"] >= 1


def test_nothing_is_stored_without_a_site_file(tmp_path):
    r, rep, tmpdir, record, calls = _case(tmp_path, "none")
    item = _item(rep)
    assert item["status"] == "ok" and "not stored: MACE_SITE_CONFIG=none" in item["detail"]
    assert not record.exists() and not list(tmp_path.rglob("site_detected.json"))
    _unchanged_exit(r, rep)


def test_a_pinned_version_is_kept(tmp_path):
    r, rep, tmpdir, record, calls = _case(tmp_path, "pinned")
    data = json.loads(record.read_text())
    assert data["pinned"] == {"lammps": "7Feb2024", "crystal": "23 v1.0.1"}
    assert data["codes"]["lammps"]["version"] == "2Aug2023_update2"
    env = {"MACE_SITE_CONFIG": str(record.with_name("site.toml"))}
    assert _versions().installed("lammps", env).version == "7Feb2024"
    assert _versions().installed("lammps", env).source == "reported"


# ---------------------------------------------------------------- 8. readers
def _record(tmp, payload):
    conf = tmp / "site.toml"
    (tmp / "site_detected.json").write_text(payload if isinstance(payload, str) else json.dumps(payload))
    return {"MACE_SITE_CONFIG": str(conf)}


def test_stored_never_raises(tmp_path):
    V = _versions()
    env = {"MACE_SITE_CONFIG": str(tmp_path / "site.toml")}
    assert V.stored(env) == {}
    for broken in ("", "{", "[1, 2]"):
        (tmp_path / "site_detected.json").write_text(broken)
        assert V.stored(env) == {}
    assert V.stored({"MACE_SITE_CONFIG": "none"}) == {}


_LAMMPS_ENTRY = {"version": "2Aug2023_update2", "source": "binary", "module": LMP_MODULE, "build": "kokkos",
                 "features": ["pkg:EXTRA-MOLECULE", "pkg:MOLECULE"]}


def test_offer_context_reads_the_record(tmp_path):
    V = _versions()
    env = _record(tmp_path, {"schema": "mace.site_detected/1", "codes": {
        "lammps": _LAMMPS_ENTRY, "crystal": {"version": "23", "source": "module", "module": "CRYSTAL/23-intel-2023a",
                                             "build": None}}, "pinned": {}})
    ctx = V.offer_context(env=env)
    assert ctx.versions == {"lammps": "2Aug2023_update2", "crystal": "23"}
    assert ctx.site_features == {"lammps": frozenset({"pkg:EXTRA-MOLECULE", "pkg:MOLECULE"})}
    # the parent output's banner over the stored "23" (bcu-f_transport.out:10-11)
    assert V.offer_context(env=env, parents={"crystal": str(C17)}).versions["crystal"] == "17 v1.0.2"
    # a pin wins over both
    data = json.loads((tmp_path / "site_detected.json").read_text())
    data["pinned"] = {"crystal": "14"}
    (tmp_path / "site_detected.json").write_text(json.dumps(data))
    assert V.offer_context(env=env, parents={"crystal": str(C17)}).versions["crystal"] == "14"
    from mace.core.selection import OfferContext
    base = OfferContext(include_hidden=True)
    assert V.offer_context(base, env=env).include_hidden is True


def test_a_default_module_without_a_module_system_is_no_hint(tmp_path):
    from mace.submission import site
    V = _versions()
    env = {"MACE_SITE_CONFIG": str(tmp_path / "site.toml"), "MACE_SITE_GROUP_CONFIG": "none",
           "MACE_MODULES_NO_PROFILE": "1", "HOME": str(tmp_path), "PATH": os.environ.get("PATH", "")}
    (tmp_path / "site.toml").write_text("")
    conf = site.load(env)
    assert V.module_hint("qe", conf, env) is None
    (tmp_path / "site.toml").write_text('[modules]\nqe = "%s"\n' % QE_MODULE)
    assert V.module_hint("qe", site.load(env), env) == QE_MODULE          # the user's site file names it


def test_mace_codes_shows_the_installed_version(tmp_path, monkeypatch):
    from mace.codes import listing
    V = _versions()
    monkeypatch.setenv("MACE_SITE_CONFIG", str(tmp_path / "site.toml"))
    rows = {r["name"]: r for r in listing.rows()}
    assert rows["lammps"]["installed"] == V.NOT_DETECTED.format(reference="2Aug2023_update2")
    assert rows["crystal"]["installed"] == V.NOT_DETECTED.format(reference="23 v1.0.1")
    assert rows["crystal"]["reference"] == "23 v1.0.1"
    _record(tmp_path, {"schema": "mace.site_detected/1", "codes": {"lammps": _LAMMPS_ENTRY}, "pinned": {}})
    rows = {r["name"]: r for r in listing.rows()}
    assert rows["lammps"]["installed"] == "2Aug2023_update2 (binary, %s)" % LMP_MODULE
    assert rows["crystal"]["installed"] == V.NOT_DETECTED.format(reference="23 v1.0.1")


# ---------------------------------------------------------------- 9. imports
def test_importing_versions_loads_no_backend():
    code = ("import sys, mace.codes.versions\n"
            "bad = [m for m in ('mace.codes.lammps', 'mace.codes.crystal', 'mace.submission.site',"
            " 'mace.utils.envmodules') if m in sys.modules]\n"
            "print(bad)\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-X", "importtime", "-c", code], cwd=REPO_ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"
    assert not re.search(r"\|\s+mace\.(codes\.(lammps|crystal)|submission\.site|utils\.envmodules)\b", r.stderr)


def test_crystal_detection_imports_run_info_only_when_called():
    code = ("import sys\nfrom mace.codes.crystal.backend import CrystalBackend\nb = CrystalBackend()\n"
            "before = 'mace.properties.defs.run_info' in sys.modules\n"
            "b.detect_version('x')\nprint(before, 'mace.properties.defs.run_info' in sys.modules)\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["False", "True"]
