"""P4-C3: the god-file sites read through the one CRYSTAL readers, and the listed changes there.

- ``CrystalPropertyExtractor._dimensionality`` is ``mace.codes.crystal.dimensionality.from_text`` (decision 23;
  no real output changes: P4-A0's proof, measured again on the suite, tests/data and the corpus).
- A1: the stored energy keys keep their meaning (pin P4-energy); the labels say which value has the corrections.
- A4: the SRB term of HF-3c and HFsol-3c counts in the corrected total (VER-srb); the functional of an
  HF-3c run is its HF3C/HFSOL3C record (VER-hf3c-functional).
- A2: ``periodic_axes`` of a molecule is () (P4-periodic-axes); every caller reads that as every axis.
- A9: optimization cycles = OPT END's POINTS; ``CYCLES ***`` = unknown + ``scf_cycles_overflow`` (P4-opt-cycles).
- A12: the DOSS run beside a BAND run is looked for beside any number of folders (P4-doss-scan).
- ``gui/setup.py``: ``_shrink_of`` reads ``shrink.shrink_record``, ``_kpath_dimensionality`` reads ``of_output``
  (P4-god); nothing else in the file changes.

The corpus parts (``test/``, gitignored) skip without it.
"""
import json
import lzma
import os
import re
import sqlite3
from pathlib import Path

import pytest

import listed_p4_god as A
from helpers import REPO_ROOT

CORPUS = REPO_ROOT / "test"
SUITE = REPO_ROOT / "examples" / "suite"
DIM_DATA = REPO_ROOT / "tests" / "data" / "crystal_dimensionality"


def _x():
    return A._extractor()


def _text(p):
    p = Path(p)
    if p.suffix == ".xz":
        with lzma.open(p, "rt", errors="replace") as fh:
            return fh.read()
    return p.read_text(errors="replace")


def _outputs(root):
    return sorted(p for p in Path(root).rglob("*") if p.name.endswith((".out", ".out.xz")) and p.is_file())


def _corpus_outputs():
    if not CORPUS.is_dir():
        pytest.skip("test/ data corpus not present (gitignored)")
    outs = _outputs(CORPUS)
    if not outs:
        pytest.skip("test/ data corpus is empty here")
    assert len(outs) >= 700, len(outs)
    return outs


def _energy_text(text):
    """The text the extractor reads energies from (an ELASTIC/EOS/QHA run: its reference cell's part)."""
    from mace.utils.calc_detection import mechanics_output_type, mechanics_reference_text
    return mechanics_reference_text(text) if mechanics_output_type(text) else text


# ---------------------------------------------------------------- 1. the routed dimensionality reader
def test_dimensionality_is_the_one_reader_on_fixtures_and_suite():
    from mace.codes.crystal.dimensionality import from_text
    from mace.utils.property_extractor import CrystalPropertyExtractor as X
    files = _outputs(DIM_DATA) + _outputs(SUITE)
    assert len(files) > 60
    for p in files:
        t = _text(p)
        assert X._dimensionality(t) == from_text(t)[0], p
    # a text with only the banner: the reader's third rule (the old body had no answer)
    assert X._dimensionality(" SLAB CALCULATION\n") == 2
    assert X._dimensionality("") is None


def test_dimensionality_is_the_one_reader_on_the_corpus():
    from mace.codes.crystal.dimensionality import from_text
    from mace.utils.property_extractor import CrystalPropertyExtractor as X
    for p in _corpus_outputs():
        t = p.read_text(errors="replace")
        assert X._dimensionality(t) == from_text(t)[0], p


# ---------------------------------------------------------------- 2. energies (A1, A4 SRB)
# total_energy_au and total_energy_corrected_au of every suite output at the W10 base (c2060029): no suite
# output prints SRB or a TOTAL ENERGY(HF) line, so neither moves.
SUITE_ENERGY = {
    "1-porous/SOD/FREQ/SOD_freq.out.xz": (-2634.4204025074, -2634.366535654216),
    "1-porous/SOD/OPT/SOD_opt.out.xz": (-2634.420161267148, -2634.366294414),
    "1-porous/SOD/SP/SOD_sp.out.xz": (-2634.4201612664, -2634.366294413216),
    "2-dense-3d/diamond/CPHF/diamond_cphf.out.xz": (-76.194117800538, -76.21718774702447),
    "2-dense-3d/diamond/ELASTIC/diamond_elastic.out.xz": (-76.194117800539, -76.21718774702548),
    "2-dense-3d/diamond/EOS/diamond_eos.out.xz": (-76.194117800537, -76.21718774702347),
    "2-dense-3d/diamond/FREQ/diamond_freq.out.xz": (-76.194553543211, -76.21762348969747),
    "2-dense-3d/diamond/OPT/diamond_opt.out.xz": (-76.19411779139007, -76.21718773781),
    "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.out.xz": (-609.55642585524, -609.7409854271318),
    "2-dense-3d/diamond/PHONON_DOS/diamond_phonon_dos.out.xz": (-609.55642585526, -609.7409854271518),
    "2-dense-3d/diamond/QHA/diamond_qha.out.xz": (-76.19411780058, -76.21718774706648),
    "2-dense-3d/diamond/SP/diamond_sp.out.xz": (-76.194117794548, -76.21718774103448),
    "3-slab-2d/4LG_AA/OPT/4LG_AA_opt.out.xz": (-3644.5832759904947, -3644.677628625),
    "3-slab-2d/graphene/OPT/graphene_opt.out.xz": (-75.92810012890754, -75.9284770196),
    "3-slab-2d/graphene/SP/graphene_sp.out.xz": (-75.928010417965, -75.92840991705722),
    "3-slab-2d/hBN/CPHF/hBN_cphf.out.xz": (-79.41239619875, -79.41040304562),
    "3-slab-2d/hBN/ELASTIC/hBN_elastic.out.xz": (-79.41239619875, -79.41040304562),
    "3-slab-2d/hBN/FREQ/hBN_freq.out.xz": (-79.412477868113, -79.410484714983),
    "3-slab-2d/hBN/OPT/hBN_opt.out.xz": (-79.41239618720695, -79.41040302274),
    "3-slab-2d/hBN/PHONON_BAND/hBN_phonon_band.out.xz": (-317.64990908932, -317.64193647679997),
    "3-slab-2d/hBN/PHONON_DOS/hBN_phonon_dos.out.xz": (-317.64990908932, -317.64193647679997),
    "3-slab-2d/hBN/QHA/hBN_qha.out.xz": (-79.412396198764, -79.410403045634),
    "3-slab-2d/hBN/SP/hBN_sp.out.xz": (-79.41239618713, -79.41040302266651),
    "4-polymer-1d/polyacetylene/CPHF/polyacetylene_cphf.out.xz": (-77.069095246304, -77.06491572673973),
    "4-polymer-1d/polyacetylene/ELASTIC/polyacetylene_elastic.out.xz": (-77.069095246304, -77.06491572673973),
    "4-polymer-1d/polyacetylene/FREQ/polyacetylene_freq.out.xz": (-77.06909402329, -77.06491450372573),
    "4-polymer-1d/polyacetylene/OPT/polyacetylene_opt.out.xz": (-77.0690952376402, -77.06491572611),
    "4-polymer-1d/polyacetylene/PHONON_BAND/polyacetylene_phonon_band.out.xz": (-154.13843247989,
                                                                                -154.13007344076146),
    "4-polymer-1d/polyacetylene/PHONON_DOS/polyacetylene_phonon_dos.out.xz": (-154.13843247989,
                                                                              -154.13007344076146),
    "4-polymer-1d/polyacetylene/QHA/polyacetylene_qha.out.xz": (-77.069095246322, -77.06491572675772),
    "4-polymer-1d/polyacetylene/SP/polyacetylene_sp.out.xz": (-77.069095238012, -77.06491572685294),
    "5-molecule-0d/EC/CPHF/EC_cphf.out.xz": (-341.14053945189, -341.1108531475458),
    "5-molecule-0d/EC/FREQ/EC_freq.out.xz": (-341.14055275169, -341.1108664473458),
    "5-molecule-0d/EC/OPT/EC_opt.out.xz": (-341.14053945189, -341.1108531475458),
    "5-molecule-0d/EC/PHONON_DOS/EC_phonon_dos.out.xz": (-341.14055275169, -341.1108664473458),
    "5-molecule-0d/EC/SP/EC_sp.out.xz": (-341.14053945189, -341.1108531475458),
    # CRY-PROP-b's SPOLBP pairs and KNbO3 (2026-11-20): the last "SCF ENDED" line's E(AU), and E(AU) + the
    # printed D3 and gCP energies (TOTAL ENERGY + DISP + GCP, as the extractor sums it)
    "2-dense-3d/KNbO3/SPOLBP/KNbO3_l0_sp.out.xz": (-879.90295676313, -879.894712675873),
    "2-dense-3d/KNbO3/SPOLBP/KNbO3_l1_sp.out.xz": (-879.9042773616, -879.896191107602),
    "2-dense-3d/diamond/SPOLBP/diamond_disp_sp.out.xz": (-75.93361671199, -75.93487731151728),
    "2-dense-3d/diamond/SPOLBP/diamond_ref_sp.out.xz": (-75.933936214585, -75.93519728922138),
    "3-slab-2d/hBN/SPOLBP/hBN_disp_sp.out.xz": (-79.412076975262, -79.41008338409459),
    "3-slab-2d/hBN/SPOLBP/hBN_ref_sp.out.xz": (-79.412395558205, -79.41040239374152),
    "4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_disp_sp.out.xz": (-77.068725923655, -77.06454623644399),
    "4-polymer-1d/polyacetylene/SPOLBP/polyacetylene_ref_sp.out.xz": (-77.069095238012, -77.06491572685296),
    "5-molecule-0d/EC/SPOLBP/EC_disp_sp.out.xz": (-341.14024749286, -341.1104624556133),
    "5-molecule-0d/EC/SPOLBP/EC_ref_sp.out.xz": (-341.1405394517, -341.11085314735584),
    "2-dense-3d/NiO/MAGNETIC/NiO/AFM-1/NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.out.xz": (-3164.1147227415, -3164.082167294239),
    "2-dense-3d/NiO/MAGNETIC/NiO/AFM-2/NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.out.xz": (-3164.1234894492, -3164.0909340019507),
    "2-dense-3d/NiO/MAGNETIC/NiO/FM/NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.out.xz": (-1582.0580012288, -1582.04172350514),
    "3-slab-2d/CrI3/MAGNETIC/CrI3/AFM-1/CrI3_SLAB_SP_symm_PBESOL03C_SOLDEF2MSVP.out.xz": (-3839.3492742298, -3839.365509753799),
    "3-slab-2d/CrI3/MAGNETIC/CrI3/FM/CrI3_SLAB_SP_symm_PBESOL03C_SOLDEF2MSVP.out.xz": (-3839.3516851887, -3839.367920712699),
}

# VER-W10's MgO HF-3c and HFsol-3c single points (CRYSTAL23, HPCC; ver-w10/hpcc_out, sha256 in VER-srb.json):
# the deciding lines and CRYSTAL's own corrected total
MGO_HF3C = (
    " == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -2.7306907267868E+02 CYCLES   7\n"
    " TOTAL ENERGY(HF)(AU)(   7) -2.7306907267868E+02 DE 4.2E-09 tst 1.3E-09 PX 1.6E-04\n"
    " D3 DISPERSION ENERGY (AU)      -5.6141565086526E-02\n"
    " GCP ENERGY (AU)                 1.2129885249253E-02\n"
    " SRB ENERGY (AU)                -5.3517240390477E-03\n"
    " TOTAL ENERGY + HF-3c(v) (AU)   -2.7311843608255E+02\n")
MGO_HFSOL3C = (
    " == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -2.7314081744295E+02 CYCLES   7\n"
    " TOTAL ENERGY(HF)(AU)(   7) -2.7314081744295E+02 DE-1.1E-08 tst 3.4E-10 PX 2.4E-04\n"
    " D3 DISPERSION ENERGY (AU)      -3.4255823506181E-02\n"
    " GCP ENERGY (AU)                 1.1627108973673E-02\n"
    " SRB ENERGY (AU)                -5.3517240390477E-03\n"
    " TOTAL ENERGY + HFsol-3c (AU)   -2.7316879788152E+02\n")
_PRINTED_3C = re.compile(r'TOTAL ENERGY \+ (?:HF-3c\(v\)|HFsol-3c|B97-3c)[^\n(]*\(AU\)\s*([-\d.E+]+)')


def test_suite_energies_keep_their_values():
    x = _x()
    seen = 0
    for p in _outputs(SUITE):
        rel = p.relative_to(SUITE).as_posix()
        props = x._extract_energy_properties(_energy_text(_text(p)))
        if rel not in SUITE_ENERGY:
            assert "total_energy_au" not in props and "total_energy_corrected_au" not in props, rel
            continue
        seen += 1
        total, corrected = SUITE_ENERGY[rel]
        assert props.get("total_energy_au") == total, rel
        assert props.get("total_energy_corrected_au") == corrected, rel
        assert "srb_energy_au" not in props, rel
    assert seen == len(SUITE_ENERGY)


def test_corpus_has_no_srb_or_hf_energy_and_corrected_is_present():
    """No corpus output prints SRB or a TOTAL ENERGY(HF) line (step 0: 0 of 707), so neither the SRB term nor
    the per-point HF lines can move a corpus energy; the corrected total is there wherever a correction is."""
    x = _x()
    for p in _corpus_outputs():
        t = p.read_text(errors="replace")
        assert "SRB ENERGY (AU)" not in t and "TOTAL ENERGY(HF)(AU)" not in t, p
        props = x._extract_energy_properties(_energy_text(t))
        if "total_energy_au" in props and any(k in props for k in ("d3_dispersion_energy_au", "gcp_energy_au")):
            assert "total_energy_corrected_au" in props, p


@pytest.mark.parametrize("text", [MGO_HF3C, MGO_HFSOL3C], ids=["HF3C", "HFSOL3C"])
def test_corrected_total_has_srb_and_equals_crystals_line(text):
    props = _x()._extract_energy_properties(text)
    printed = float(_PRINTED_3C.search(text).group(1))
    assert props["srb_energy_au"] == -5.3517240390477E-03
    assert props["srb_energy_ev"] == pytest.approx(props["srb_energy_au"] * 27.211386245988, rel=1e-12)
    assert props["total_energy_corrected_au"] == pytest.approx(printed, abs=1e-8)
    # the plain energy has none of the corrections
    assert props["total_energy_au"] == float(re.search(r'TOTAL ENERGY\(HF\)\(AU\)\(\s*\d+\)\s*(\S+)', text).group(1))


def test_srb_alone_makes_a_corrected_total():
    text = (" TOTAL ENERGY(DFT)(AU)(   7) -1.0000000000000E+02 DE 1.0E-09\n"
            " SRB ENERGY (AU)                -5.0000000000000E-03\n")
    props = _x()._extract_energy_properties(text)
    assert props["total_energy_corrected_au"] == -100.0 + -0.005


def test_energy_labels_say_which_value_has_the_corrections():
    from mace.properties import display
    assert display.describe("total_energy_au")["label"] == "E<sub>total</sub> without D3/gCP/SRB"
    assert display.describe("total_energy_corrected_ev")["label"] == "E<sub>total</sub> (final, corrections included)"
    from mace.utils import property_keys as PK
    assert "whichever of D3, gCP and SRB the method has" in PK.KEYS["total_energy_corrected_au"].description


# ---------------------------------------------------------------- M12: the energy of an HF optimization
# VER-FIX's MgO HF-3c OPT (CRYSTAL23, HPCC; vf_mgo_HF3C_opt2.out, sha256 c1112afe..., the lines of P4-hf-energy.json):
# from point 2 on, TOTAL ENERGY(HF) is the corrected total; the last point's D3, gCP and SRB follow OPT END
HF3C_OPT = (
    ' CELL OPTIMIZATION - POINT    1\n'
    ' == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -2.7306638125594E+02 CYCLES   7\n'
    ' TOTAL ENERGY(HF)(AU)(   7) -2.7306638125594E+02 DE 5.1E-09 tst 1.3E-09 PX 1.8E-04\n'
    ' D3 DISPERSION ENERGY (AU)      -5.4531795377734E-02\n'
    ' GCP ENERGY (AU)                 1.1426263679387E-02\n'
    ' SRB ENERGY (AU)                -4.8023231478872E-03\n'
    ' TOTAL ENERGY HF-3c (AU)        -2.7311428911078E+02\n'
    ' CELL OPTIMIZATION - POINT    2\n'
    ' TOTAL ENERGY(HF)(AU)(   5) -2.7312275941984E+02     DE (AU)   -8.470E-03\n'
    ' CELL OPTIMIZATION - POINT    3\n'
    ' TOTAL ENERGY(HF)(AU)(   5) -2.7312645881965E+02     DE (AU)   -3.699E-03\n'
    ' * OPT END - FAILED    * E(AU):  -2.731264588196E+02  POINTS    3 *\n'
    ' ENERGY CONTRIBUTIONS OF SEMICLASSICAL CORRECTIONS\n'
    '  D3 DISPERSION ENERGY (AU)      -6.415587498393E-02\n'
    '  GCP ENERGY (AU)                 1.582994477355E-02\n'
    '  SRB ENERGY (AU)                -8.658634330755E-03\n'
)


def test_hf_optimization_energy_is_the_final_points():
    p = _x()._extract_energy_properties(HF3C_OPT)
    d3, gcp, srb = -6.415587498393E-02, 1.582994477355E-02, -8.658634330755E-03
    assert p["total_energy_corrected_au"] == -2.731264588196E+02
    assert p["total_energy_au"] == pytest.approx(-2.731264588196E+02 - d3 - gcp - srb, abs=1e-10)
    assert p["total_energy_plus_d3_au"] == pytest.approx(-2.731264588196E+02 - gcp - srb, abs=1e-10)
    assert p["srb_energy_au"] == srb
    # not the first point's bare HF energy (what the first '== SCF ENDED' line holds)
    assert abs(p["total_energy_au"] - -2.7306638125594E+02) > 1e-3


def test_hf_optimization_stopped_before_opt_end():
    cut = HF3C_OPT.split(" * OPT END")[0]
    p = _x()._extract_energy_properties(cut)
    d3, gcp, srb = -5.4531795377734E-02, 1.1426263679387E-02, -4.8023231478872E-03   # point 1's, the last printed
    assert p["total_energy_corrected_au"] == -2.7312645881965E+02
    assert p["total_energy_au"] == pytest.approx(-2.7312645881965E+02 - d3 - gcp - srb, abs=1e-10)


def test_plain_rhf_optimizations_report_the_last_point():
    x = _x()
    assert x._extract_energy_properties((DIM_DATA / "c6_slabcut_fullopt.out").read_text())["total_energy_au"] \
        == -813.67991253663
    assert x._extract_energy_properties((DIM_DATA / "c5_slabcut_opt.out").read_text())["total_energy_au"] \
        == -813.64531236496


# ---------------------------------------------------------------- VER (b): the functional of an HF-3c run
def test_functional_of_hf3c_runs():
    deck = ("mgo_HF3C\nCRYSTAL\n0 0 0\n225\n4.207\n2\n12 0 0 0\n8 0.5 0.5 0.5\nBASISSET\nMINIX\nHF3C\nEND\n"
            "SHRINK\n10 20\nEND\n")
    assert A.functional_of("", deck) == "HF3C"
    assert A.functional_of("", deck.replace("MINIX\nHF3C", "SOLMINIX\nHFSOL3C")) == "HFSOL3C"
    assert A.functional_of("", deck.replace("MINIX\nHF3C", "MINIX\nUHF\nHF3C")) == "HF3C"
    assert A.functional_of("", deck.replace("MINIX\nHF3C", "MINIX\nUHF")) == "HF"
    assert A.functional_of("", deck.replace("MINIX\nHF3C", "MINIX\nDFT\nPBE\nENDDFT")) == "PBE"


# ---------------------------------------------------------------- 3. periodic_axes (A2)
def test_periodic_axes_of_molecules_is_empty_on_the_suite():
    from mace.utils.property_extractor import CrystalPropertyExtractor as X
    ec = _outputs(SUITE / "5-molecule-0d" / "EC")
    assert ec
    for p in ec:
        t = _text(p)
        if X._dimensionality(t) == 0:
            assert X.periodic_axes(t) == (), p
    assert X.periodic_axes(" DIMENSIONALITY OF THE SYSTEM      0\n") == ()
    assert X.periodic_axes(" DIMENSIONALITY OF THE SYSTEM      2\n") == ("xx", "yy")
    assert X.periodic_axes(None) == ("xx", "yy", "zz")


def test_periodic_axes_of_molecules_is_empty_on_the_corpus():
    from mace.utils.property_extractor import CrystalPropertyExtractor as X
    n = 0
    for p in _corpus_outputs():
        t = p.read_text(errors="replace")
        if X._dimensionality(t) == 0:
            n += 1
            assert X.periodic_axes(t) == (), p
    assert n >= 300, n


def _transport_dirs():
    dirs = sorted(p.parent for p in SUITE.rglob("*transport.out*"))
    if CORPUS.is_dir():
        dirs += sorted({p.parent for p in (CORPUS / "TRANSPORT").rglob("*.out")}) if (CORPUS / "TRANSPORT").is_dir() \
            else []
    return dirs


def _transport_props(folder, tmp, monkeypatch, old_axes):
    """The extractor's transport properties of the run in ``folder`` (copied, decompressed); with
    ``old_axes`` the base rule of periodic_axes (all three axes for a molecule)."""
    from mace.utils.property_extractor import CrystalPropertyExtractor as X
    work = tmp / folder.name
    work.mkdir(parents=True)
    for f in folder.iterdir():
        if f.is_file():
            (work / f.name.removesuffix(".xz")).write_bytes(
                lzma.open(f).read() if f.suffix == ".xz" else f.read_bytes())
    results = []
    for out in sorted(work.glob("*.out")):
        content = out.read_text(errors="replace")
        if old_axes:
            dim = X._dimensionality(content)
            monkeypatch.setattr(X, "periodic_axes", staticmethod(
                lambda c, d=dim: ("xx", "yy", "zz")[:d] if d in (1, 2) else ("xx", "yy", "zz")))
        results.append(json.loads(json.dumps(_x()._extract_transport_properties(content, out), default=str)))
        monkeypatch.undo()
    return results


def test_transport_averages_do_not_move(tmp_path, monkeypatch):
    dirs = _transport_dirs()
    assert len(dirs) >= 6
    for i, d in enumerate(dirs):
        new = _transport_props(d, tmp_path / f"n{i}", monkeypatch, False)
        old = _transport_props(d, tmp_path / f"o{i}", monkeypatch, True)
        assert new == old, d


def test_transport_averages_of_a_molecule_do_not_move(tmp_path, monkeypatch):
    """No real TRANSPORT output is of a molecule: diamond's, read as 0D, stands in for one."""
    src = SUITE / "2-dense-3d" / "diamond" / "TRANSPORT"
    mol = tmp_path / "mol" / "TRANSPORT"
    mol.mkdir(parents=True)
    for f in src.iterdir():
        data = lzma.open(f).read() if f.suffix == ".xz" else f.read_bytes()
        name = f.name.removesuffix(".xz")
        if name.endswith(".out"):
            data = b" DIMENSIONALITY OF THE SYSTEM      0\n" + data
        (mol / name).write_bytes(data)
    new = _transport_props(mol, tmp_path / "n", monkeypatch, False)
    old = _transport_props(mol, tmp_path / "o", monkeypatch, True)
    assert new == old and any(k.endswith("_avg") for k in new[0]), sorted(new[0])[:20]


# ---------------------------------------------------------------- 5. cycles (A9)
DIA_FINALRUN = (
    " CELL OPTIMIZATION - POINT    1\n"
    " CELL OPTIMIZATION - POINT    2\n"
    " CONVERGENCE TESTS SATISFIED AFTER   2 ENERGY AND GRADIENT CALCULATIONS\n"
    " FINALRUN OPTION: RE-STARTING OPTIMIZATION\n"
    " CELL OPTIMIZATION - POINT    3\n"
    " CONVERGENCE TESTS SATISFIED AFTER   3 ENERGY AND GRADIENT CALCULATIONS\n"
    " * OPT END - CONVERGED * E(AU):  -7.621718784637E+01  POINTS    3 *\n")
STAR = (" == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -1.1755459987172E+03 CYCLES ***\n"
        " TOTAL ENERGY(DFT)(AU)(***) -1.1755459987172E+03 DE-5.7E-10 tester 1.1E-10\n")


def test_optimization_cycles_are_opt_end_points():
    assert A.cycles_of(DIA_FINALRUN, "optimization_cycles") == 3
    assert A.cycles_of(DIA_FINALRUN, "optimization_converged") is True
    no_end = DIA_FINALRUN.rsplit(" * OPT END", 1)[0]
    assert A.cycles_of(no_end, "optimization_cycles") == 2


def test_scf_cycles_overflow():
    assert A.cycles_of(STAR, "scf_cycles") is None
    assert A.cycles_of(STAR, "scf_cycles_overflow") is True
    early = (" == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -1.1E+03 CYCLES  12\n"
             " TOTAL ENERGY(DFT)(AU)( 12) -1.1E+03 DE-5.7E-10\n") + STAR
    assert A.cycles_of(early, "scf_cycles") is None
    assert A.cycles_of(early, "scf_cycles_overflow") is True
    later = STAR + " TOTAL ENERGY(DFT)(AU)(  9) -1.1E+03     DE (AU)    1.0E-06\n"
    assert A.cycles_of(later, "scf_cycles") == 9
    assert A.cycles_of(later, "scf_cycles_overflow") is None


_POINTS = re.compile(r'OPT END - CONVERGED.*?POINTS\s+(\d+)')
_TESTS = re.compile(r'CONVERGENCE TESTS SATISFIED AFTER\s+(\d+)\s+ENERGY AND GRADIENT CALCULATIONS')


def test_corpus_cycles():
    from mace.utils.calc_detection import is_optimization_output, mechanics_output_type, mechanics_reference_text
    moved, star = [], []
    for p in _corpus_outputs():
        t = p.read_text(errors="replace")
        c = mechanics_reference_text(t) if mechanics_output_type(t) else t
        if is_optimization_output(c):
            pts, tests = _POINTS.search(c), _TESTS.search(c)
            got = A.cycles_of(c, "optimization_cycles")
            if pts:
                assert got == int(pts.group(1)), p
                if tests and tests.group(1) != pts.group(1):
                    moved.append(p.name)
        if "CYCLES ***" in t:
            star.append(p.relative_to(CORPUS).as_posix())
            assert A.cycles_of(t, "scf_cycles") is None, p
            assert A.cycles_of(t, "scf_cycles_overflow") is True, p
    assert len(moved) == 47, len(moved)
    assert sorted(star) == [
        "FREQ/Ag1_sym_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2_opt_B3LYP-D3-D3_optimized_freq_B3LYP-D3-D3_optimized.out",
        "SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_graphene.out"]


# ---------------------------------------------------------------- 4. DB <-> GUI parity of the new keys
def _properties_tab_rows(tmp_path, monkeypatch, values):
    """The Properties tab's rows (``properties_routes._rows_of``, what ``run_view`` sends) of ``values``
    saved through the extractor's save path into a fresh materials.db."""
    from mace.gui import properties_routes as R
    from mace.utils.property_extractor import CrystalPropertyExtractor
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "m.db"
    x = CrystalPropertyExtractor(db_path=str(db))
    x.save_properties_to_database(
        {"_metadata": {"material_id": "m", "calc_id": None, "output_file": str(tmp_path / "m.out"),
                       "extracted_at": "2026-10-30T00:00:00", "extractor_version": "1.0"}, **values})
    conn = sqlite3.connect(db)
    try:
        rows, _, _ = R._rows_of(conn, {"calc_id": None, "material_id": "m"}, material_scope=True)
    finally:
        conn.close()
    return {r["name"]: r for r in rows}


def test_scf_cycles_overflow_is_registered_labeled_and_in_the_properties_tab(tmp_path, monkeypatch):
    from mace.properties import display
    from mace.utils import property_keys as PK
    assert PK.known("scf_cycles_overflow")
    assert display.describe("scf_cycles_overflow")["label"] == "SCF cycles above 999"
    by = _properties_tab_rows(tmp_path, monkeypatch, {"scf_cycles_overflow": True})
    assert by["scf_cycles_overflow"]["label"] == "SCF cycles above 999"
    assert by["scf_cycles_overflow"]["value"] in (True, 1)


def test_srb_energy_is_registered_labeled_and_in_the_properties_tab(tmp_path, monkeypatch):
    from mace.utils import property_keys as PK
    for name in ("srb_energy_au", "srb_energy_ev"):
        assert PK.known(name), name
    by = _properties_tab_rows(tmp_path, monkeypatch, {"srb_energy_au": -5.3517240390477E-03,
                                                      "srb_energy_ev": -5.3517240390477E-03 * 27.211386245988})
    assert by["srb_energy_au"]["label"] == "E<sub>SRB</sub>"
    assert by["srb_energy_au"]["value"] == pytest.approx(-5.3517240390477E-03)


# ---------------------------------------------------------------- 6. the DOSS run beside a BAND run (A12)
def test_doss_beside_more_than_2000_folders():
    band = " CRYSTAL - PROPERTIES - TYPE OF CALCULATION :  RESTRICTED CLOSED SHELL\n"
    assert A.doss_beside_of(band, 2001, 1) == "d02000/run_doss.DOSS.DAT"
    assert A.doss_beside_of(band, 2001, 2) is None
    assert A.doss_beside_of(band, 3, 1) == "d00002/run_doss.DOSS.DAT"


# ---------------------------------------------------------------- 7. gui/setup.py
def _old_shrink_of(deck):
    """``mace.gui.setup._shrink_of`` at the W10 base (the oracle the routed body must agree with)."""
    lines = deck.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "SHRINK" and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            more = lines[i + 2].strip() if nxt.split()[:1] == ["0"] and i + 2 < len(lines) else ""
            return (nxt + (" / " + more if more else "")).strip()
    return None


def _decks():
    roots = [REPO_ROOT / "examples", REPO_ROOT / "tests"] + ([CORPUS] if CORPUS.is_dir() else [])
    return sorted(p for r in roots for p in r.rglob("*") if p.name.endswith((".d12", ".d12.xz")) and p.is_file())


def test_shrink_of_reads_the_one_parser():
    from mace.gui import setup
    decks = _decks()
    assert len(decks) >= 100
    with_shrink = 0
    for p in decks:
        t = _text(p)
        assert setup._shrink_of(t) == _old_shrink_of(t), p
        with_shrink += setup._shrink_of(t) is not None
    assert with_shrink >= 50
    assert setup._shrink_of("t\nSHRINK\n0 16\n8 8 1\nEND\n") == "0 16 / 8 8 1"
    assert setup._shrink_of("t\nEND\n") is None


def test_kpath_dimensionality_is_of_output(tmp_path):
    from mace.codes.crystal.dimensionality import of_output
    from mace.gui import setup
    assert setup._kpath_dimensionality(None) == 3
    assert setup._kpath_dimensionality(str(tmp_path / "missing.out")) == 3
    files = _outputs(DIM_DATA) + [p for p in _outputs(SUITE) if p.suffix == ".out"]
    for p in files:
        want = of_output(str(p))[0]
        assert setup._kpath_dimensionality(str(p)) == (3 if want is None else want), p
    assert setup._kpath_dimensionality(str(DIM_DATA / "c1_slabcut.out")) == 2
    assert setup._kpath_dimensionality(str(DIM_DATA / "c3_nanotube.out")) == 1

