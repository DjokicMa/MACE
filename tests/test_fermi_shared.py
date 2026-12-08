"""P4-J (A8, B17): one Fermi reader (mace.codes.crystal.properties.fermi_level.output_fermi).

The stored fermi_energy_au, the GUI's E_F (the band + DOS pair check) and CrystalRead.fermi read one rule:
the most precise value the output prints for its final geometry. In order: a conductor's EFERMI(AU); an
insulator's valence-band maximum (the largest TOP OF VALENCE BANDS of the final edge block, never the
last such line); the properties ENERGY RANGE line's EFERMI (5 decimals); the FERMI ENERGY forms (3 digits).
A molecule's value is its HOMO (Fermi.kind, fermi_label). workflow_fermi takes a workflow's value from
its BAND/DOSS outputs, else an SP, else an OPT (B17). Suite outputs are decompressed into tmp_path; no
corpus is needed.
"""
import ast
import contextlib
import io
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import REPO_ROOT
from mace.constants import HARTREE_TO_EV
from mace.codes.crystal.properties import fermi_level as FL

SCF_DIRS = ("SP", "OPT", "BAND", "DOSS")
DOSS_EF = -0.07797                  # tests/test_fermi_level.py: the diamond DOSS run's EFERMI (its NEWK)


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    from mace import examples_suite as ES
    return ES.copy_suite(tmp_path_factory.mktemp("fermi_shared") / "s")


def _outputs(root):
    return sorted(p for p in root.rglob("*.out") if p.parent.name in SCF_DIRS)


def _stored(path):
    """fermi_energy_au of an extraction (no database), or None."""
    from mace.utils.property_extractor import CrystalPropertyExtractor
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    with contextlib.redirect_stdout(io.StringIO()):
        return x.extract_all_properties(Path(path)).get("fermi_energy_au")


def _ev(au):
    return None if au is None else au * HARTREE_TO_EV


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) < 1e-9


# ------------------------------------------------------------------ 1. parity
def test_the_db_the_gui_and_the_facade_agree_on_every_suite_output(suite):
    from mace.codes.crystal.backend import CrystalBackend
    from mace.gui.results import _fermi_ev
    outs = _outputs(suite)
    assert len(outs) == 24, [p.name for p in outs]
    backend, bad = CrystalBackend(), []
    for p in outs:
        gui, db, facade = _fermi_ev(p, p), _ev(_stored(p)), backend.fermi(p).energy_ev
        if not (_same(gui, db) and _same(db, facade)):
            bad.append((p.name, gui, db, facade))
    assert not bad, bad


def test_a_fort25_beside_its_output_takes_the_outputs_value(suite, tmp_path):
    from mace.gui.results import _fermi_ev, half_domain
    pairs = [(f, f.with_suffix(".out")) for f in sorted(suite.rglob("*.f25"))]
    assert len(pairs) == 20 and all(out.is_file() for _, out in pairs), [f.name for f, _ in pairs]
    # a phonon fort.25 has no Fermi level: the GUI never asks for one (_run_facts), so 13 electronic pairs remain
    # (6 at F_P3; + 4 potential maps and 3 COOP files of the suite, V1-P456)
    pairs = [(f, out) for f, out in pairs if half_domain(f) != "phonon"]
    assert len(pairs) == 13, [f.name for f, _ in pairs]
    bad = [(f.name, _fermi_ev(f, out), _ev(_stored(out))) for f, out in pairs
           if not _same(_fermi_ev(f, out), _ev(_stored(out)))]
    assert not bad, bad
    # with no output beside it, a fort.25 still gives its header's E_F (the GUI's fort.25 rule)
    shutil.copy(suite / "3-slab-2d" / "graphene" / "BAND" / "graphene_band.f25", tmp_path)
    assert _fermi_ev(tmp_path / "graphene_band.f25", None) == pytest.approx(-0.149516 * HARTREE_TO_EV, abs=1e-6)


# ------------------------------------------------------------------ 2. precedence (excerpts of the suite)
SCF_TITLE = " CRYSTAL - SCF - TYPE OF CALCULATION :  UNRESTRICTED OPEN SHELL\n"
SOD_SCF_LINE = " N. OF SCF CYCLES                9  FERMI ENERGY              -0.297E+00\n"     # SOD_doss.out:113
SOD_RANGE = " ENERGY RANGE (A.U.)  -66.20973 -  25.56137 EFERMI  -0.29666\n"                    # SOD_band.out:197
SOD_EDGES = """
    ALPHA      ELECTRONS
 INSULATING STATE
 TOP OF VALENCE BANDS -    BAND     90; K   10; EIG -2.9666259E-01 AU
 TOP OF VALENCE BANDS -    BAND     90; K    1; EIG -3.0365796E-01 AU
 BOTTOM OF VIRTUAL BANDS - BAND     91; K    1; EIG  2.0456392E-02 AU
 INDIRECT ENERGY BAND GAP:   8.6293 eV

    BETA       ELECTRONS
 INSULATING STATE
 TOP OF VALENCE BANDS -    BAND     90; K   10; EIG -2.9666259E-01 AU
 TOP OF VALENCE BANDS -    BAND     90; K    1; EIG -3.0365796E-01 AU
 BOTTOM OF VIRTUAL BANDS - BAND     91; K    1; EIG  2.0456392E-02 AU
 INDIRECT ENERGY BAND GAP:   8.6293 eV
"""                                                                                         # SOD_doss.out:147-159
HBN_EDGES = """
    ALPHA      ELECTRONS
 INSULATING STATE
 TOP OF VALENCE BANDS -    BAND      6; K   30; EIG -2.3963315E-01 AU
 TOP OF VALENCE BANDS -    BAND      6; K    1; EIG -2.9857419E-01 AU
 BOTTOM OF VIRTUAL BANDS - BAND      7; K   30; EIG -1.4589299E-02 AU
 DIRECT ENERGY BAND GAP:   6.1238 eV
 BOTTOM OF VIRTUAL BANDS - BAND      7; K    1; EIG  1.6461413E-01 AU

    BETA       ELECTRONS
 INSULATING STATE
 TOP OF VALENCE BANDS -    BAND      6; K   30; EIG -2.3963315E-01 AU
 TOP OF VALENCE BANDS -    BAND      6; K    1; EIG -2.9857419E-01 AU
 BOTTOM OF VIRTUAL BANDS - BAND      7; K   30; EIG -1.4589299E-02 AU
 DIRECT ENERGY BAND GAP:   6.1238 eV
 BOTTOM OF VIRTUAL BANDS - BAND      7; K    1; EIG  1.6461413E-01 AU
"""                                                                                         # hBN_sp.out:588-602
CONDUCTING = (" POSSIBLY CONDUCTING STATE - EFERMI(AU) -1.4951593E-01 (RES. CHARGE  1.78E-15;IT.  6)\n")  # graphene_doss:132


def _read(tmp_path, text, name="x.out"):
    p = tmp_path / name
    p.write_text(text)
    return FL.output_fermi(p)


def test_efermi_au_beats_every_other_row(tmp_path):
    fl = _read(tmp_path, SCF_TITLE + SOD_SCF_LINE + SOD_RANGE + CONDUCTING)
    assert fl.value_au == -0.14951593 and "EFERMI(AU)" in fl.note


def test_an_insulators_final_block_beats_the_energy_range_and_the_3_digit_form(tmp_path):
    assert _read(tmp_path, SOD_SCF_LINE + SOD_RANGE + SOD_EDGES).value_au == -0.29666259


def test_the_energy_range_efermi_beats_the_3_digit_form(tmp_path):
    assert _read(tmp_path, SOD_SCF_LINE + SOD_RANGE).value_au == -0.29666
    assert _read(tmp_path, SOD_SCF_LINE).value_au == -0.297


def test_the_vbm_is_the_largest_top_never_the_last_line(tmp_path):
    fl = _read(tmp_path, SCF_TITLE + HBN_EDGES)
    assert fl.value_au == -0.23963315 and fl.value_au != -0.29857419


def test_a_conducting_cycle_before_an_insulating_end_is_not_the_value(tmp_path):
    # 21 corpus SP/FREQ outputs: early cycles conducting, the SCF ends an insulator
    assert _read(tmp_path, SCF_TITLE + CONDUCTING + HBN_EDGES).value_au == -0.23963315


def test_a_multi_point_opt_with_its_edges_at_point_1_has_no_value(tmp_path):
    point = " COORDINATE AND CELL OPTIMIZATION - POINT    {}\n"
    two = SCF_TITLE + point.format(1) + SOD_EDGES + point.format(2) + " TOTAL ENERGY(DFT)(AU)( 5) -1.0E+03\n"
    assert _read(tmp_path, two).value_au is None
    assert _read(tmp_path, SCF_TITLE + point.format(1) + CONDUCTING + point.format(2)).value_au is None
    # its FERMI ENERGY after OPT END (graphene_opt.out:818) is the final geometry's
    end = " * OPT END - CONVERGED * E(AU):  -7.592847701960E+01  POINTS    4 *\n   FERMI ENERGY:                 -1.4849422E-01 Ha\n"
    assert _read(tmp_path, SCF_TITLE + point.format(1) + CONDUCTING + point.format(2) + end).value_au == -0.14849422


def test_the_extractor_delegates_keep_their_names():
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor as X
    text = SCF_TITLE + HBN_EDGES
    assert X._final_scf_blocks(text) == FL.final_scf_blocks(text)
    assert X._after_last_opt_point("a\n OPTIMIZATION - POINT    2\nb") == "OPTIMIZATION - POINT    2\nb"


# ------------------------------------------------------------------ 3. the placeholder
def test_the_placeholder_goes_through_run_fermi(suite, tmp_path):
    fl = FL.output_fermi(suite / "2-dense-3d" / "diamond" / "BAND" / "diamond_band.out")
    assert fl.derived and fl.file_au == -1.0 and fl.value_au == pytest.approx(DOSS_EF, abs=2e-5)
    alone = _read(tmp_path, " N. OF SCF CYCLES                6  FERMI ENERGY              -0.100E+01\n")
    assert alone.value_au is None and alone.file_au == -1.0 and "SPINLOCK" in alone.note


# ------------------------------------------------------------------ 4. HOMO
def test_a_molecules_value_is_labeled_homo(suite, monkeypatch):
    from mace.properties import display, registry
    ec = FL.output_fermi(suite / "5-molecule-0d" / "EC" / "SP" / "EC_sp.out")
    assert ec.kind == "homo" and ec.value_au == -0.28925146
    assert FL.output_fermi(suite / "2-dense-3d" / "diamond" / "BAND" / "diamond_band.out").kind == "fermi"
    assert FL.fermi_label(0) == FL.fermi_label("MOLECULE") == FL.fermi_label("0D") == "HOMO"
    assert {FL.fermi_label(v) for v in (3, 2, 1, "CRYSTAL", "SLAB", "POLYMER", None, "x")} == {"E_F"}
    assert display.describe("fermi_energy_au", dimensionality=0)["label"] == "HOMO"
    assert display.describe("fermi_energy_au", dimensionality="MOLECULE")["label_plain"] == "HOMO"
    assert display.describe("fermi_energy_au", dimensionality=3)["label"] == "E<sub>F</sub>"
    assert display.describe("fermi_energy_au")["label"] == "E<sub>F</sub>"
    assert display.describe("fermi_energy_note", dimensionality=0)["label"] != "HOMO"
    # the registry branch: a derived Fermi output
    out = SimpleNamespace(label="E<sub>F</sub>", category="electronic", unit="eV", type="float", group=None,
                          precision=4, description="", blob=False)
    prop = SimpleNamespace(category="electronic", group=None, description="", name="stub", version=1, source="",
                           interactive=False)
    monkeypatch.setattr(registry, "output_of", lambda name: out if name == "fermi_energy_ev" else None)
    monkeypatch.setattr(registry, "owner_of", lambda name: prop if name == "fermi_energy_ev" else None)
    assert display.describe("fermi_energy_ev", dimensionality=0)["label"] == "HOMO"
    assert display.describe("fermi_energy_ev", dimensionality=3)["label"] == "E<sub>F</sub>"


def test_the_properties_tab_labels_a_molecules_fermi_energy_homo():
    from mace.gui import properties_routes as PR
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE materials (material_id TEXT PRIMARY KEY, formula TEXT, dimensionality TEXT);
        CREATE TABLE properties (material_id TEXT, calc_id TEXT, property_name TEXT, property_value REAL,
            property_value_text TEXT, property_unit TEXT, property_category TEXT, extractor_script TEXT,
            extracted_at TEXT);
        INSERT INTO materials VALUES ('ec', 'C3H4O3', 'MOLECULE'), ('dia', 'C', 'CRYSTAL');
        INSERT INTO properties VALUES ('ec', 'c1', 'fermi_energy_au', -0.289, '-0.289', 'Hartree', 'electronic', 'x', NULL);
        INSERT INTO properties VALUES ('dia', 'c2', 'fermi_energy_au', -0.078, '-0.078', 'Hartree', 'electronic', 'x', NULL);
    """)
    for cid, mid, want in (("c1", "ec", "HOMO"), ("c2", "dia", "E<sub>F</sub>")):
        calc = {"calc_id": cid, "material_id": mid, "calc_type": "SP", "output_file": None}
        rows, _, _ = PR._rows_of(conn, calc)
        assert [r["label"] for r in rows if r["name"] == "fermi_energy_au"] == [want]
    row = PR._row("fermi_energy_au", -0.289, "-0.289", "Hartree", "electronic", "x", None,
                  {"calc_id": None, "material_id": None}, False, None, dimensionality="MOLECULE")
    assert row["label"] == "HOMO"


# ------------------------------------------------------------------ 5. workflow_fermi (B17)
def test_band_beats_sp_beats_opt_whatever_the_order(suite):
    g = suite / "3-slab-2d" / "graphene"
    band, sp, opt = g / "BAND" / "graphene_band.out", g / "SP" / "graphene_sp.out", g / "OPT" / "graphene_opt.out"
    for parents in ([opt, sp, band], [band, opt, sp], [sp, band, opt]):
        r = FL.workflow_fermi(None, parents)
        assert (r.source, r.tier) == (band, 0) and r.fermi.value_au == -0.14952
    r = FL.workflow_fermi(None, [opt, sp])
    assert (r.source, r.tier) == (sp, 1) and r.fermi.value_au == -0.14951632
    r = FL.workflow_fermi(None, [opt])
    assert (r.source, r.tier) == (opt, 2) and r.fermi.value_au == -0.14849422


def test_a_placeholder_band_needs_its_band_data(suite, tmp_path):
    d = suite / "2-dense-3d" / "diamond" / "BAND"
    sp = suite / "1-porous" / "SOD" / "SP" / "SOD_sp.out"
    lone = tmp_path / "w" / "BAND"
    lone.mkdir(parents=True)
    shutil.copy(d / "diamond_band.out", lone)
    r = FL.workflow_fermi(None, [lone / "diamond_band.out", sp])
    assert (r.source, r.tier) == (sp, 1)
    r = FL.workflow_fermi(None, [sp, d / "diamond_band.out"])
    assert (r.source, r.tier) == (d / "diamond_band.out", 0) and r.fermi.derived
    assert r.fermi.value_au * HARTREE_TO_EV == pytest.approx(-2.1217, abs=1e-3)


def test_an_opt_without_a_final_value_and_a_freq_parent_give_none(suite, tmp_path):
    s = suite / "1-porous" / "SOD"
    iso = tmp_path / "iso"
    for sub, name in (("OPT", "SOD_opt.out"), ("FREQ", "SOD_freq.out")):
        (iso / sub).mkdir(parents=True)
        shutil.copy(s / sub / name, iso / sub)
    assert FL.output_fermi(iso / "FREQ" / "SOD_freq.out").known       # a FREQ output has one, but is no source
    r = FL.workflow_fermi(iso / "OPT" / "SOD_opt.out", [iso / "FREQ" / "SOD_freq.out", tmp_path / "missing.out",
                                                        tmp_path])
    assert not r.fermi.known and r.source is None and r.tier is None
    assert r.fermi.note == FL.NO_WORKFLOW_FERMI


def test_the_runs_band_and_doss_siblings_are_candidates(suite):
    sp = suite / "1-porous" / "SOD" / "SP" / "SOD_sp.out"
    r = FL.workflow_fermi(sp, [])
    assert r.tier == 0 and r.source.name in ("SOD_doss.out", "SOD_band.out") and r.fermi.known


# ------------------------------------------------------------------ 6. one reader
#: the modules under mace/ other than fermi_level.py that still compile a FERMI ENERGY / EFERMI / FERMI LEVEL
#: pattern, with how many and why (the pin's not_changed sites)
OTHER_READERS = {
    # the band analysis's zero (:2436-2445 fallback, the _fermi_band loop), OPT END's FERMI ENERGY: (the gap
    # classification), the DOSS.DAT footer
    "mace/codes/crystal/properties/extractor.py": 6,
    "mace/orbitals/outfile.py": 2,          # the orbitals' own edges (the NEWK EFERMI; its docstring quotes it)
    "mace/defects/outputs.py": 1,           # efermi(): defect formation energies
    "mace/codes/crystal/facts.py": 1,       # _CONDUCTING: per-cycle facts
    # 2026-11-04 (FIX-W16b): moved from Crystal_d12/ and Crystal_d3/ by P3M-A, out of this scan's reach
    # before; not new readers; consolidation is P3M-B's/P6's question
    "mace/codes/crystal/d12/soc_ecp.py": 1,           # the conducting-state check that adds SMEAR (EFERMI(AU))
    "mace/codes/crystal/d3/d3_interactive.py": 3,     # get_band_info_from_output: FERMI ENERGY, EFERMI(AU) x2
}
_TOKENS = ("FERMI ENERGY", "EFERMI", "FERMI LEVEL")
_REGEXY = ("\\s", "\\(", "\\d", "\\b", "[-", "[=")


def _regex_literals(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and any(t in n.value.upper() for t in _TOKENS) and any(r in n.value for r in _REGEXY)]


def test_one_reader_of_the_fermi_energy():
    found = {}
    for p in sorted((REPO_ROOT / "mace").rglob("*.py")):
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel == "mace/codes/crystal/properties/fermi_level.py":
            continue
        n = len(_regex_literals(p))
        if n:
            found[rel] = n
    assert found == OTHER_READERS
