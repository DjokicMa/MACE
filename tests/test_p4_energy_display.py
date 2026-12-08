"""P4-C5: the corrected total is the reported final energy (ruling A1), and the run card reads the
dimensionality through the one CRYSTAL reader (decision 23).

* ``mace.properties.headline``: the corrected total when a run has it, else the plain total; the plain
  value beside it only when the final one is corrected; labels that name the terms the run has.
* The run card (``mace.gui.runinfo.meta_job``, what /api/out/meta returns through ``runinfo.card``):
  ``energy_au``/``energy_ev`` are the headline, ``energy_plain_*`` the value without D3/gCP/SRB,
  ``energy_ev_per_atom`` stays the plain value per atom. ``shell.js`` shows both with their labels.
* ``facts()``: ``energy_ev`` is the headline of the extractor's energy reading wherever the extractor
  has one, else the value it gave before (the last optimization point or SCF cycle); ``scf_cycles``
  is None for an SCF CRYSTAL ended with ``CYCLES ***`` (more than 999 cycles).
* The gallery's captions (and so ``mace plotting --gallery``) show the corrected total.
* The run card's dimensionality is ``mace.codes.crystal.dimensionality.from_text``.
The corpus parts need test/ (skipped without it).
"""
import lzma
import math
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import CORPUS, MACE_CLI, REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite"
SHELL_JS = REPO_ROOT / "mace" / "gui" / "static" / "js" / "shell.js"
SI_PLAIN = REPO_ROOT / "tests" / "data" / "orbitals" / "scf" / "si.out"
DIM_FIXTURES = REPO_ROOT / "tests" / "data" / "crystal_dimensionality"
OVERFLOW = ("SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_graphene.out",
            "FREQ/Ag1_sym_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2_opt_B3LYP-D3-D3_optimized_freq_"
            "B3LYP-D3-D3_optimized.out")


def _ev():
    from mace.constants import HARTREE_TO_EV
    return HARTREE_TO_EV


def _suite_out(rel, dest):
    """A decompressed copy of the suite output REL (``.out`` or ``.out.xz``) in DEST."""
    src = SUITE / rel
    out = dest / Path(rel).name.replace(".xz", "")
    if src.suffix == ".xz":
        out.write_bytes(lzma.decompress(src.read_bytes()))
    else:
        shutil.copyfile(src, out)
    return out


def _suite_outputs(dest):
    files = sorted(p for p in SUITE.rglob("*") if p.name.endswith((".out", ".out.xz")))
    return [_suite_out(p.relative_to(SUITE).as_posix(), _mk(dest, i)) for i, p in enumerate(files)]


def _mk(root, i):
    d = root / str(i)
    d.mkdir()
    return d


def _extractor():
    from mace.utils.property_extractor import CrystalPropertyExtractor
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    x.run_derived = False
    return x


def _energy_props(text):
    from mace.codes.crystal.detect import mechanics_reference_text
    return _extractor()._extract_energy_properties(mechanics_reference_text(text))


def _base_rule(res):
    """facts()'s energy (eV) and cycles before P4-C5 (the 1.1.7 base): the last optimization point
    with an energy, else the last cycle of the last SCF block with cycles."""
    points = [p for p in res.get("points") or [] if p.get("energy_au") is not None]
    if points:
        energy, cycles = points[-1]["energy_au"], points[-1].get("scf_cycles")
    else:
        blocks = [b for b in (res.get("scf") or {}).get("detail") or [] if b.get("cycles")]
        if not blocks:
            return None, None
        energy, cycles = blocks[-1]["cycles"][-1].get("etot"), blocks[-1]["cycles"][-1].get("cyc")
    ev = None if energy is None else float(energy) * _ev()
    if ev is not None and not math.isfinite(ev):
        ev = None
    return ev, (cycles if type(cycles) is int and cycles >= 0 else None)


# ------------------------------------------------------------------ 1. the rule
def test_final_and_plain_energy():
    from mace.properties import headline as H
    both = {"total_energy_au": -10.0, "total_energy_corrected_au": -10.5, "d3_dispersion_energy_au": -0.2,
            "gcp_energy_au": 0.1, "srb_energy_au": -0.4}
    assert H.final_energy(both) == (-10.5, "total_energy_corrected")
    assert H.plain_energy(both) == -10.0
    assert H.final_label(both) == "Final energy (D3/gCP/SRB included)"
    plain = {"total_energy_au": -10.0}
    assert H.final_energy(plain) == (-10.0, "total_energy") and H.plain_energy(plain) is None
    assert H.final_label(plain) == "Final energy"
    nan = {"total_energy_au": -10.0, "total_energy_corrected_au": float("nan"), "d3_dispersion_energy_au": -0.2}
    assert H.final_energy(nan) == (-10.0, "total_energy") and H.plain_energy(nan) is None
    assert H.final_label(nan) == "Final energy"
    assert H.final_energy({}) == (None, "") and H.plain_energy({}) is None
    assert H.final_energy({"total_energy_au": "x", "total_energy_corrected_au": True}) == (None, "")
    d3 = {"total_energy_au": -10.0, "total_energy_corrected_au": -10.2, "d3_dispersion_energy_au": -0.2}
    assert H.final_label(d3) == "Final energy (D3 included)"
    gcp = dict(d3, gcp_energy_ev=1.0)
    assert H.final_label(gcp) == "Final energy (D3/gCP included)"
    central = {"total_energy_corrected_au": -10.2}        # a FREQ restarted from a wavefunction
    assert H.final_energy(central) == (-10.2, "total_energy_corrected") and H.plain_energy(central) is None
    assert H.final_label(central) == "Final energy (corrections included)"
    assert H.PLAIN_LABEL == "without D3/gCP/SRB"


# ------------------------------------------------------------------ 2. the run card
@pytest.mark.parametrize("rel,label", [("2-dense-3d/diamond/OPT/diamond_opt.out.xz", "Final energy (D3 included)"),
                                       ("2-dense-3d/diamond/SP/diamond_sp.out.xz", "Final energy (D3 included)"),
                                       ("3-slab-2d/hBN/OPT/hBN_opt.out.xz", "Final energy (D3/gCP included)")])
def test_run_card_shows_the_corrected_total(rel, label, tmp_path):
    from mace.gui import runinfo
    from mace.properties.defs import run_info
    out = _suite_out(rel, tmp_path)
    en = _energy_props(out.read_text(errors="replace"))
    m = runinfo.meta_job(path=str(out))
    assert m["energy_au"] == en["total_energy_corrected_au"] and m["energy_source"] == "total_energy_corrected"
    assert m["energy_ev"] == pytest.approx(en["total_energy_corrected_au"] * _ev(), abs=1e-9)
    assert m["energy_plain_au"] == en["total_energy_au"]
    assert m["energy_plain_ev"] == pytest.approx(en["total_energy_au"] * _ev(), abs=1e-9)
    assert m["energy_label"] == label
    assert m["energy_ev_per_atom"] == run_info.energy_per_atom_ev(en["total_energy_au"], m["atoms"])
    assert abs(m["energy_au"] - m["energy_plain_au"]) > 1e-6


def test_run_card_without_corrections_is_unchanged():
    from mace.gui import runinfo
    m = runinfo.meta_job(path=str(SI_PLAIN))
    en = _energy_props(SI_PLAIN.read_text(errors="replace"))
    assert "total_energy_corrected_au" not in en
    assert m["energy_au"] == en["total_energy_au"]                    # the base's value: the plain total
    assert m["energy_ev"] == en["total_energy_au"] * _ev()
    assert m["energy_plain_au"] is None and m["energy_plain_ev"] is None
    assert m["energy_source"] == "total_energy" and m["energy_label"] == "Final energy"


# ------------------------------------------------------------------ 3. facts()
def _facts_check(files, rel):
    """(mismatches, counts) of facts() against the extractor's headline / the base rule."""
    from mace import codes
    from mace.properties import headline
    from mace.utils import out_convergence
    backend = codes.get("crystal")
    bad, n = [], {"headline": 0, "base": 0, "overflow": 0}
    for p in files:
        text = p.read_text(errors="ignore")
        fid = p.relative_to(rel).as_posix()
        facts = backend.facts(p)
        final = headline.final_energy(_energy_props(text))[0]
        base_e, base_c = _base_rule(out_convergence.parse(p))
        if final is not None:
            n["headline"] += 1
            if facts.energy_ev is None or abs(facts.energy_ev - final * _ev()) > 1e-6:
                bad.append((fid, "energy", facts.energy_ev, final * _ev()))
        else:
            n["base"] += 1
            if facts.energy_ev != base_e:
                bad.append((fid, "energy (base)", facts.energy_ev, base_e))
        if re.search(r"== SCF ENDED[^\n]*CYCLES\s+\*+\s*\n", text):
            n["overflow"] += 1
            if facts.scf_cycles is not None:
                bad.append((fid, "cycles (overflow)", facts.scf_cycles, None))
        elif facts.scf_cycles != base_c:
            bad.append((fid, "cycles", facts.scf_cycles, base_c))
    return bad, n


def test_facts_energy_is_the_headline_suite(tmp_path):
    files = _suite_outputs(tmp_path)
    bad, n = _facts_check(files, tmp_path)
    print("[p4-c5] suite facts():", n)
    assert not bad, bad
    assert n["headline"] >= 30


def test_facts_energy_is_the_headline_corpus():
    files = sorted(CORPUS.glob("*/*.out")) if CORPUS.is_dir() else []
    if not files:
        pytest.skip("test/ corpus not present")
    bad, n = _facts_check(files, CORPUS)
    print("[p4-c5] corpus facts():", n)
    assert not bad, bad
    assert n["overflow"] == 2 and n["base"] >= 3


def test_facts_cycles_overflow_corpus():
    if not all((CORPUS / r).is_file() for r in OVERFLOW):
        pytest.skip("test/ corpus not present")
    from mace import codes
    for r in OVERFLOW:
        assert codes.get("crystal").facts(CORPUS / r).scf_cycles is None, r


def test_facts_cycles_constructed(tmp_path):
    from mace import codes
    block = (" CYC 998 ETOT(AU) -1.175545998797E+03 DETOT  9.52E-10 tst  2.24E-11 PX  1.08E-06\n"
             " CYC 999 ETOT(AU) -1.175545998778E+03 DETOT  1.86E-08 tst  1.22E-08 PX  8.67E-06\n"
             " == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -1.1755459987172E+03 CYCLES %s\n")
    for printed, expect in (("***", None), ("999", 999)):
        p = tmp_path / ("c%s.out" % expect)
        p.write_text(block % printed)
        assert codes.get("crystal").facts(p).scf_cycles == expect, printed


# ------------------------------------------------------------------ 4. the gallery and its CLI
def _gallery_db(path, out_rel):
    c = sqlite3.connect(str(path))
    c.executescript("CREATE TABLE materials (material_id TEXT PRIMARY KEY, formula TEXT NOT NULL);"
                    "CREATE TABLE calculations (calc_id TEXT PRIMARY KEY, material_id TEXT, output_file TEXT, input_file TEXT,"
                    " work_dir TEXT, created_at TEXT);"
                    "CREATE TABLE properties (material_id TEXT, calc_id TEXT, property_name TEXT, property_value REAL,"
                    " property_unit TEXT, extracted_at TEXT);")
    c.execute("INSERT INTO materials VALUES ('hBN', 'B2N2')")
    c.execute("INSERT INTO calculations VALUES ('c1', 'hBN', ?, NULL, NULL, '2026-01-01')", (out_rel,))
    c.executemany("INSERT INTO properties VALUES ('hBN', 'c1', ?, ?, ?, '2026-01-01')",
                  [("total_energy_au", -79.41239619, "Ha"), ("total_energy_ev", -79.41239619 * _ev(), "eV"),
                   ("total_energy_corrected_au", -79.41040302, "Ha"),
                   ("total_energy_corrected_ev", -79.41040302 * _ev(), "eV")])
    c.commit()
    c.close()


def test_gallery_captions_show_the_corrected_total(tmp_path):
    from mace.plotting import gallery as G
    runs = tmp_path / "runs"
    runs.mkdir()
    out = _suite_out("3-slab-2d/hBN/OPT/hBN_opt.out.xz", runs)
    _gallery_db(tmp_path / "materials.db", "runs/" + out.name)
    row = G.captions([out])["rows"][0]
    assert row["material_id"] == "hBN" and row["energy_eV"] == round(-79.41040302 * _ev(), 6)
    csv_p = tmp_path / "caps.csv"
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", "--gallery", "opt", str(runs),
                        "-o", str(tmp_path / "g.svg"), "--caption-csv", str(csv_p)],
                       cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert format(-79.41040302 * _ev(), ".4f") in p.stdout
    assert csv_p.read_text().splitlines()[1].split(",")[4] == str(round(-79.41040302 * _ev(), 6))


# ------------------------------------------------------------------ 5. the run card's dimensionality
def _dims(files):
    from mace.codes.crystal.dimensionality import from_text
    from mace.gui import runinfo
    words = {0: "MOLECULE", 1: "POLYMER", 2: "SLAB", 3: "CRYSTAL"}
    bad = []
    for p in files:
        d = from_text(p.read_text(errors="replace"))[0]
        got = runinfo.meta_job(path=str(p))["dimensionality"]
        if got != (None if d is None else words[d]):
            bad.append((p.name, got, d))
    return bad


def test_run_card_dimensionality_is_the_one_reader_fixtures_and_suite(tmp_path):
    fixtures = sorted(DIM_FIXTURES.glob("*.out"))
    suite = _suite_outputs(tmp_path)
    assert not _dims(fixtures + suite)
    from mace.gui import runinfo
    assert runinfo.meta_job(path=str(DIM_FIXTURES / "c1_slabcut_doss.out"))["dimensionality"] == "SLAB"


def test_run_card_dimensionality_is_the_one_reader_corpus():
    files = sorted(CORPUS.glob("*/*.out")) if CORPUS.is_dir() else []
    if not files:
        pytest.skip("test/ corpus not present")
    assert not _dims(files)


# ------------------------------------------------------------------ 6. the route and the row
def test_out_meta_payload_has_the_new_keys(tmp_path):
    from mace.gui import runinfo
    from mace.utils import out_convergence
    out = _suite_out("2-dense-3d/diamond/SP/diamond_sp.out.xz", tmp_path)
    card = runinfo.card(runinfo.meta_job(path=str(out)), out_convergence.parse(out))
    for k in ("energy_au", "energy_ev", "energy_plain_au", "energy_plain_ev", "energy_source", "energy_label",
              "energy_ev_per_atom", "dimensionality"):
        assert k in card, k
    assert card["energy_plain_ev"] is not None and card["dimensionality"] == "CRYSTAL"


def test_shell_js_row_shows_the_label_and_the_plain_value():
    # the run card's energy rows (UXR2-a, U-006): one template from the first m.energy_ev line to the table's end
    lines = SHELL_JS.read_text(encoding="utf-8").splitlines()
    i = next(n for n, ln in enumerate(lines) if "m.energy_ev" in ln)
    j = next(n for n in range(i, len(lines)) if "</table>" in lines[n])
    rows = "\n".join(lines[i:j + 1])
    assert "m.energy_label" in rows and "m.energy_plain_ev" in rows
    # with corrections: the final energy, then the plain total in a row of its own with the plain value per atom
    assert ('${row(m.energy_label || "Final energy", `${m.energy_ev.toFixed(6)} eV`)}'
            '${row("Without D3/gCP/SRB", `${m.energy_plain_ev.toFixed(6)} eV${m.energy_ev_per_atom') in rows
    # without them: one row, the final energy and its value per atom
    assert ': row(m.energy_label || "Final energy", `${m.energy_ev.toFixed(6)} eV${m.energy_ev_per_atom' in rows
