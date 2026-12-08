"""Spontaneous polarization by the Berry phase (SPOLBP) as opt2d3's tenth calculation type.

CRYSTAL23 manual sec. 14.18, pp. 361-362: three runs, NEWK + POLARI on the lambda = 0 structure (unit 27 saved),
the same on the lambda = 1 structure, then SPOLBP with the two saved files as units 28 and 29. Comments (p. 361):
1 an even number of electrons in the cell; 2 the same cell parameters, only the atomic positions differ; 3 the same
computational parameters (TOLINTEG, POLEORDR, ...); 4 the same NEWK for both, IS at least 4, IFE = 0 (NEWK, p. 346:
a molecule's NEWK has only IFE NPR); 7 each component is defined to within a whole number of the quantum of
polarization, which the third run prints. The manual's own example (p. 362) is KNbO3: Deck 1 P4/mmm (a 3.997,
c 4.063 Angstrom; K 0.5 0.5 0.5, O I 0 0 0.5, O II 0.5 0 0, Nb 0 0 0) and Deck 2 the same cell with ATOMDISP along
z: K -0.023, both O II -0.042, O I -0.040 (the deck's comments; as CRYSTAL numbers Deck 2's atoms the displaced
atom 2 is O I at 0 0 0.5, which TESTGEOM showed on HPCC, so the structure here is the one the comments name).

The runs in tests/data/cry_prop/ are CRYSTAL23 runs on HPCC (dev-amd24, 2026-11-18; MANIFEST.json): the two SCFs
KNbO3_l0_sp (Deck 1) and KNbO3_l1_sp (Deck 2's comments) written by `mace convert` with the example suite's
settings (HSEsol-3c, SOLDEF2MSVP, SPIN), their scratch line read as <scratch>; then the three properties runs of
the decks opt2d3 writes for them. Measured there: POLARI writes unit 27 under Pproperties; the third run needs a
fort.9 (either structure's) and prints P and QUANTUM in C/m**2.
"""
import json
import math
import lzma
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = REPO_ROOT / "tests" / "data" / "cry_prop"
TEMPLATE = REPO_ROOT / "mace" / "submission" / "submit_prop.sh"
E_C = 1.602176634e-19                # elementary charge, C (CODATA 2018, exact)
# The manual's KNbO3 (p. 362): the cell and both structures' fractional coordinates (Deck 2 by its comments)
KNBO3_CELL = (3.997, 4.063)
DECK1 = {"K": [(0.5, 0.5, 0.5)], "O": [(0.0, 0.0, 0.5), (0.5, 0.0, 0.0)], "Nb": [(0.0, 0.0, 0.0)]}
DECK2 = {"K": [(0.5, 0.5, 0.5 - 0.023)], "O": [(0.0, 0.0, 0.5 - 0.040), (0.5, 0.0, 0.0 - 0.042)],
         "Nb": [(0.0, 0.0, 0.0)]}


def _pair(tmp_path, f9=True):
    """The KNbO3 pair beside each other: <x>_sp.out, .d12 and (``f9``) a stand-in .f9."""
    for lam in ("l0", "l1"):
        (tmp_path / f"KNbO3_{lam}_sp.out").write_bytes(lzma.decompress((DATA / f"KNbO3_{lam}_sp.out.xz").read_bytes()))
        shutil.copyfile(DATA / f"KNbO3_{lam}_sp.d12", tmp_path / f"KNbO3_{lam}_sp.d12")
        if f9:
            (tmp_path / f"KNbO3_{lam}_sp.f9").write_text(f"wavefunction {lam}")
    return tmp_path / "KNbO3_l1_sp.out", tmp_path / "KNbO3_l0_sp.out"


def _opt2d3(cwd, *extra, stdin=None, structure="KNbO3_l1_sp.out"):
    args = [sys.executable, str(MACE_CLI), "--no-banner", "opt2d3", "-i", structure, "-t", "SPOLBP", *extra]
    if stdin is None and "--config-file" not in extra:
        args.append("--non-interactive")
    return subprocess.run(args, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=170)


def _config(path, **conf):
    path.write_text(json.dumps({"version": "1.0", "type": "d3_configuration", "calculation_type": "SPOLBP",
                                "configuration": {"calculation_type": "SPOLBP", **conf}}))
    return path.name


def _decks(d):
    return sorted(p.name for p in d.glob("*.d3"))


# ------------------------------------------------------------------ 13. no reference
def test_no_reference_is_refused_with_one_line_and_no_deck(tmp_path):
    _pair(tmp_path)
    r = _opt2d3(tmp_path)
    assert r.returncode != 0
    said = [l for l in (r.stdout + r.stderr).splitlines() if "SPOLBP needs a reference" in l]
    assert len(said) == 1 and "--reference FILE" in said[0], r.stdout[-2000:] + r.stderr[-2000:]
    assert _decks(tmp_path) == []


# ------------------------------------------------------------------ 14. the pair checks (comments 1-3)
def _edited(path, old, new):
    """An output edited here from the real run (marked as edited: one record changed, the rest CRYSTAL's)."""
    text = path.read_text()
    assert text.count(old) >= 1, old
    path.write_text(text.replace(old, new))


@pytest.mark.parametrize("old, new, said", [
    # comment 2: another cell (the wave function's lattice parameters, as the SCF prints them)
    ("     3.99700000     3.99700000     4.06300000    90.000000",
     "     3.99700000     3.99700000     4.10000000    90.000000",
     ["the cells differ", "c 4.1", "c 4.063", "comment 2"]),
    # comment 1: an odd electron count
    ("N. OF ELECTRONS PER CELL    56", "N. OF ELECTRONS PER CELL    57",
     ["odd number of electrons per cell (57)", "comment 1"]),
    # comment 3: another TOLINTEG (T1 8 -> 7)
    ("COULOMB OVERLAP TOL         (T1) 10**   -8", "COULOMB OVERLAP TOL         (T1) 10**   -7",
     ["TOLINTEG differs (7 8 8 9 24 / 8 8 8 9 24)", "comment 3"]),
])
def test_each_check_refuses_with_its_reason_and_the_two_values(tmp_path, old, new, said):
    structure, _ = _pair(tmp_path)
    _edited(structure, old, new)
    r = _opt2d3(tmp_path, "--reference", "KNbO3_l0_sp.out")
    text = r.stdout + r.stderr
    assert r.returncode != 0 and _decks(tmp_path) == [], text[-2000:]
    for s in said:
        assert s in text, (s, text[-2000:])


def test_a_reference_without_its_wavefunction_is_refused(tmp_path):
    _pair(tmp_path)
    (tmp_path / "KNbO3_l0_sp.f9").unlink()
    r = _opt2d3(tmp_path, "--reference", "KNbO3_l0_sp.out")
    assert r.returncode != 0 and "no wavefunction KNbO3_l0_sp.f9 beside the reference output" in r.stdout + r.stderr
    assert _decks(tmp_path) == []


def test_the_structure_itself_is_not_a_reference(tmp_path):
    _pair(tmp_path)
    r = _opt2d3(tmp_path, "--reference", "KNbO3_l1_sp.out")
    assert r.returncode != 0 and "the reference is the structure's own output" in r.stdout + r.stderr


# ------------------------------------------------------------------ 15. the three decks
def test_a_valid_pair_writes_the_three_decks_crystal_ran(tmp_path):
    _pair(tmp_path)
    r = _opt2d3(tmp_path, "--reference", "KNbO3_l0_sp.out")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert _decks(tmp_path) == ["KNbO3_l1_spolbp.d3", "KNbO3_l1_spolbp_pol.d3", "KNbO3_l1_spolbp_ref.d3"]
    # NEWK IS ISP (the parents' SHRINK 12 24: IS at least 4) / IFE NPR = 0 0 / POLARI / END, the same for both
    for part in ("ref", "pol"):
        deck = (tmp_path / f"KNbO3_l1_spolbp_{part}.d3").read_text()
        assert deck.split("\n") == ["NEWK", "12 24", "0 0", "POLARI", "END"]
        assert deck.rstrip("\n") == (DATA / f"KNbO3_l1_spolbp_{part}.d3").read_text().rstrip("\n")
    assert (tmp_path / "KNbO3_l1_spolbp.d3").read_text().split("\n") == ["SPOLBP", "END"]
    # each POLARI deck with its structure's wavefunction; the third with the structure's (either works)
    assert (tmp_path / "KNbO3_l1_spolbp_ref.f9").read_text() == "wavefunction l0"
    assert (tmp_path / "KNbO3_l1_spolbp_pol.f9").read_text() == "wavefunction l1"
    assert (tmp_path / "KNbO3_l1_spolbp.f9").read_text() == "wavefunction l1"


@pytest.mark.parametrize("newk, line", [([8, 16], "8 16"), ([6, 6], "6 6")])
def test_the_mesh_setting_changes_both_polari_decks_together(tmp_path, newk, line):
    _pair(tmp_path)
    cfg = _config(tmp_path / "c.json", reference="KNbO3_l0_sp.out", newk=newk)
    r = _opt2d3(tmp_path, "--config-file", cfg)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    for part in ("ref", "pol"):
        assert (tmp_path / f"KNbO3_l1_spolbp_{part}.d3").read_text().split("\n")[:3] == ["NEWK", line, "0 0"]


@pytest.mark.parametrize("newk", [[3, 6], [8, 4], "dense"])
def test_a_mesh_below_the_manuals_is_refused(tmp_path, newk):
    _pair(tmp_path)
    cfg = _config(tmp_path / "c.json", reference="KNbO3_l0_sp.out", newk=newk)
    r = _opt2d3(tmp_path, "--config-file", cfg)
    assert r.returncode != 0 and "IS at least 4" in r.stdout + r.stderr


def test_the_answers_on_stdin_take_the_reference_and_the_mesh(tmp_path):
    _pair(tmp_path)
    r = _opt2d3(tmp_path, stdin="KNbO3_l0_sp.out\n2\n8 16\n")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Reference structure's output (λ = 0)" in r.stdout
    assert (tmp_path / "KNbO3_l1_spolbp_pol.d3").read_text().split("\n")[1] == "8 16"


def test_a_two_component_parent_is_refused(tmp_path, monkeypatch, capsys):
    from mace.codes.crystal.d3 import CRYSTALOptToD3 as G
    structure, _ = _pair(tmp_path)
    gen = G.D3Generator(str(structure), "SPOLBP", str(tmp_path), reference=str(tmp_path / "KNbO3_l0_sp.out"))
    monkeypatch.setattr(gen, "parent_is_two_component", lambda: True)
    assert gen.generate_d3({"calculation_type": "SPOLBP", "reference": str(tmp_path / "KNbO3_l0_sp.out")}) is None
    err = capsys.readouterr()
    assert "POLARI/SPOLBP is not among the properties CRYSTAL23 supports from a 2c-SCF (manual sec. 6.4, p. 183" \
        in err.out + err.err


# ------------------------------------------------------------------ 16. the job template's two blocks
STUB = """#!/bin/bash
# Stand-in for Pproperties: what its working folder holds when it starts; STUB_POLARI writes a POLARI run's unit 27
ls -1 | sort > "$DIR/$JOB.listing"
for u in 28 29; do echo "fort.$u=$(cat fort.$u 2>/dev/null || echo missing)" >> "$DIR/$JOB.units"; done
if [ -n "$STUB_POLARI" ]; then echo "unit 27 of $JOB" > fort.27; fi
echo " TTTTTTTTTTTTTTTTTTTTTTTTTTTTTT END         TELAPSE        0.10 TCPU        0.05"
"""


def listed_template_lines(text, prefix):
    """The lines of the template ``text`` (a file under mace/submission/) that start with ``prefix``."""
    return [l for l in (REPO_ROOT / "mace" / "submission" / text).read_text().split("\n") if l.startswith(prefix)]


# the two blocks (and their comments): what the template gained; without them it is the 1.1.6 template
BLOCK_PREFIXES = ('[ -f "$DIR/$JOB.f28" ]', '[ -f "$DIR/$JOB.f29" ]', "[ -f fort.27 ]", "# SPOLBP (CRYSTAL23 manual",
                  "# (the reference structure) and $JOB.f29", "# POLARI (one of the two preliminary runs")


def _template_without_the_blocks(tmp_path):
    lines = TEMPLATE.read_text().split("\n")
    kept = [l for l in lines if not l.startswith(BLOCK_PREFIXES)]
    assert len(lines) - len(kept) == 6
    p = tmp_path / "submit_prop_without.sh"
    p.write_text("\n".join(kept))
    return p


def _job(tmp_path, name, template, files=(), polari=False):
    from test_scratch_guard import NO_HPCC_USER
    import stat
    d = tmp_path / name
    d.mkdir()
    (d / "j.d3").write_text("NEWK\n12 24\n0 0\nPOLARI\nEND" if polari else "SPOLBP\nEND")
    (d / "j.f9").write_text("wavefunction")
    for f in files:
        (d / f).write_text(f"{f} beside the deck")
    subprocess.run(["bash", str(template), "j"], cwd=d, check=True, capture_output=True, text=True)
    stubs = tmp_path / f"stubs_{name}"
    stubs.mkdir()
    for n, text in (("mpirun", STUB), ("python", "#!/bin/bash\nexit 0\n")):
        (stubs / n).write_text(text)
        (stubs / n).chmod((stubs / n).stat().st_mode | stat.S_IEXEC)
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(tmp_path), "SLURM_SUBMIT_DIR": str(d), "SLURM_NTASKS": "1",
           "EBROOTCRYSTAL": str(tmp_path), "SCRATCH": str(tmp_path / f"scr_{name}"), "USER": NO_HPCC_USER}
    if polari:
        env["STUB_POLARI"] = "1"
    (tmp_path / f"scr_{name}").mkdir()
    r = subprocess.run(["bash", str(d / "j.sh")], cwd=d, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return d


def test_a_deck_with_its_units_beside_it_gets_them_staged(tmp_path):
    d = _job(tmp_path, "with", TEMPLATE, files=("j.f28", "j.f29"))
    assert (d / "j.units").read_text().split() == ["fort.28=j.f28", "beside", "the", "deck", "fort.29=j.f29",
                                                   "beside", "the", "deck"]


def test_a_polari_run_keeps_unit_27_beside_its_output(tmp_path):
    d = _job(tmp_path, "polari", TEMPLATE, polari=True)
    assert (d / "j.f27").read_text().strip() == "unit 27 of j"


@pytest.mark.parametrize("polari", [False, True])
def test_a_job_without_the_files_runs_as_with_the_template_before(tmp_path, polari):
    """No .f28/.f29 beside the deck and (polari False) no unit 27 written: the same folder when the code starts and
    the same files beside the output as with the template without the two blocks."""
    new = _job(tmp_path, "new", TEMPLATE, polari=polari)
    old = _job(tmp_path, "old", _template_without_the_blocks(tmp_path), polari=polari)
    assert (new / "j.listing").read_text() == (old / "j.listing").read_text() == "INPUT\nfort.9\n"
    names = lambda d: sorted(p.name for p in d.iterdir() if p.name not in ("j.sh",))
    if polari:
        assert names(new) == sorted(names(old) + ["j.f27"])
    else:
        assert names(new) == names(old)


def test_the_listed_pin_names_the_two_blocks():
    pin = json.loads((REPO_ROOT / "tests" / "data" / "listed_changes" / "CRY-PROP-b-spolbp-template.json").read_text())
    assert pin["needs_approval"] is True and pin["approval"]["quote"].strip().endswith("7 a")
    got = {c["id"]: listed_template_lines(c["text"], *c["args"]) for c in pin["cases"]}
    assert got == {c["id"]: c["expect"] for c in pin["cases"]}


# ------------------------------------------------------------------ 17. the submit steps of the third deck
def _three(tmp_path):
    for name in ("x_spolbp", "x_spolbp_ref", "x_spolbp_pol"):
        shutil.copyfile(DATA / f"KNbO3_l1_{name[2:]}.d3", tmp_path / f"{name}.d3")
        (tmp_path / f"{name}.f9").write_text("wavefunction")
    return tmp_path / "x_spolbp.d3"


def test_mace_submit_names_the_missing_run_then_stages_the_units(tmp_path, capsys):
    from mace.submission import properties
    _three(tmp_path)
    assert properties._d3_refused(str(tmp_path), "x_spolbp.d3", "x_spolbp", False) is True
    out = capsys.readouterr().out
    assert "x_spolbp_ref.d3 and x_spolbp_pol.d3 first" in out and "Not submitted" in out
    (tmp_path / "x_spolbp_ref.f27").write_text("unit 27 ref")
    assert properties._d3_refused(str(tmp_path), "x_spolbp.d3", "x_spolbp", False) is True
    assert "run x_spolbp_pol.d3 first" in capsys.readouterr().out
    (tmp_path / "x_spolbp_pol.f27").write_text("unit 27 pol")
    assert properties._d3_refused(str(tmp_path), "x_spolbp.d3", "x_spolbp", False) is False
    assert (tmp_path / "x_spolbp.f28").read_text() == "unit 27 ref"
    assert (tmp_path / "x_spolbp.f29").read_text() == "unit 27 pol"
    # the two POLARI decks are submitted as any properties deck
    assert properties._d3_refused(str(tmp_path), "x_spolbp_ref.d3", "x_spolbp_ref", False) is False


def test_mace_run_orders_the_chain_and_stages_the_units(tmp_path):
    from mace.submission import local_run
    main = _three(tmp_path)
    (tmp_path / "x_sp.d12").write_text("x\nCRYSTAL\n0 0 0\n1\n4.0\n1\n1 0 0 0\nEND\n")
    decks = local_run.plan(local_run.collect_decks([main, tmp_path / "x_spolbp_ref.d3",
                                                    tmp_path / "x_spolbp_pol.d3", tmp_path / "x_sp.d12"]))
    assert [d.job for d in decks] == ["x_sp", "x_spolbp_pol", "x_spolbp_ref", "x_spolbp"]
    by = {d.job: d for d in decks}
    # the reference's POLARI deck runs on its own .f9 (the reference structure's), never the SCF's
    assert by["x_spolbp_ref"].parent is None and by["x_spolbp_pol"].parent is by["x_sp"]
    third = by["x_spolbp"]
    third.parent = None
    for p in third.parts:
        p.status = "completed"
    stop = local_run.StopFlag()
    assert "x_spolbp_ref.f27" in local_run.prop_ready(third, stop)
    (tmp_path / "x_spolbp_ref.f27").write_text("r")
    (tmp_path / "x_spolbp_pol.f27").write_text("p")
    assert local_run.prop_ready(third, stop) is None
    assert (tmp_path / "x_spolbp.f28").read_text() == "r" and (tmp_path / "x_spolbp.f29").read_text() == "p"
    by["x_spolbp_pol"].status = "failed"
    assert local_run.prop_ready(third, stop) == "its POLARI run x_spolbp_pol did not complete"


# ------------------------------------------------------------------ 18. the reader
def _printed(text, word):
    """The x y z of a printed line ("P ..." or "QUANTUM ..."), read here by its own pattern."""
    m = re.search(rf"^\s*{word}\s+(\S+)\s+(\S+)\s+(\S+)\s*$", text, re.M)
    return [float(x) for x in m.groups()]


def test_the_reader_takes_the_vector_the_modulus_and_the_quantum():
    from mace.codes.crystal.properties.spolbp import read_spolbp
    text = (DATA / "KNbO3_l1_spolbp.out").read_text()
    got = read_spolbp(text=text)
    assert got["polarization"] == _printed(text, "P") == [0.0, 0.0, 0.358931]
    assert got["quantum"] == _printed(text, "QUANTUM") == [0.986581, 0.986581, 1.002872]
    assert got["modulus"] == pytest.approx(0.358931, abs=1e-12)
    assert got["cell"] == {"a": 3.997, "b": 3.997, "c": 4.063, "alpha": 90.0, "beta": 90.0, "gamma": 90.0,
                           "volume": 64.91052}
    # system A (to the left) is the reference (lambda = 0), B the structure: the manual's two decks
    assert [a["frac"] for a in got["atoms_a"]][0] == [0.5, 0.5, 0.5]
    assert [a["frac"] for a in got["atoms_b"]][0] == [0.5, 0.5, 0.477]


def test_the_quantum_is_e_r_over_v_in_c_per_m2():
    """The printed quantum is e R / V (comment 7) in C/m**2: computed here from the printed cell with the exact
    elementary charge; CRYSTAL's own constants agree to 1e-5 relative (measured: 8e-6 on c, 2.4e-5 on a: the
    tolerance is 3e-5)."""
    from mace.codes.crystal.properties.spolbp import read_spolbp
    from mace.properties.units import polarization_quantum_c_m2
    got = read_spolbp(text=(DATA / "KNbO3_l1_spolbp.out").read_text())
    cell = got["cell"]
    for length, q in ((cell["a"], got["quantum"][0]), (cell["b"], got["quantum"][1]), (cell["c"], got["quantum"][2])):
        mine = E_C * length * 1e-10 / (cell["volume"] * 1e-30)
        assert mine == pytest.approx(q, rel=3e-5)
        assert polarization_quantum_c_m2(length, cell["volume"]) == pytest.approx(mine, rel=1e-12)


def test_extraction_stores_the_polarization_and_its_rows(tmp_path):
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    out = tmp_path / "KNbO3_l1_spolbp.out"
    shutil.copyfile(DATA / "KNbO3_l1_spolbp.out", out)
    props = CrystalPropertyExtractor().extract_all_properties(out)
    assert props["calculation_type"] == "SPOLBP" and props["spolbp_part"] == "SPOLBP"
    sp = props["spontaneous_polarization"]
    assert sp["polarization_c_m2"] == [0.0, 0.0, 0.358931] and sp["quantum_c_m2"] == [0.986581, 0.986581, 1.002872]
    # a POLARI run has no result of its own: it is one of the parts
    polari = tmp_path / "KNbO3_l1_spolbp_ref.out"
    shutil.copyfile(DATA / "KNbO3_l1_spolbp_ref.out", polari)
    part = CrystalPropertyExtractor().extract_all_properties(polari)
    assert part["calculation_type"] == "SPOLBP" and part["spolbp_part"] == "POLARI"
    assert "spontaneous_polarization" not in part


def test_the_rows_and_the_half_quantum_note():
    from mace.properties.defs.polarization import _polarization

    class Ctx:
        def __init__(self, v):
            self.v = v

        def value(self, key):
            return self.v
    rows = _polarization(Ctx({"polarization_c_m2": [0.0, 0.0, 0.358931], "quantum_c_m2": [0.986581, 0.986581,
                                                                                            1.002872]}))
    assert rows["polarization_z_c_m2"] == 0.358931 and rows["polarization_modulus_c_m2"] == pytest.approx(0.358931)
    assert rows["polarization_quantum_x_c_m2"] == 0.986581 and "polarization_note" not in rows
    beyond = _polarization(Ctx({"polarization_c_m2": [0.0, 0.0, 0.6], "quantum_c_m2": [1.0, 1.0, 1.0]}))
    assert beyond["polarization_note"].startswith("Pz: beyond half the quantum") and "comment 7" in beyond[
        "polarization_note"]


def test_the_polarization_units_convert():
    from mace.properties import units
    assert units.info("polarization_z_c_m2")["dim"] == "polarization"
    assert units.convert(0.358931, "polarization", "C/m²", "μC/cm²") == pytest.approx(35.8931)
    # the atomic unit, e / bohr^2, from the exact constants written out here (bohr 0.529177210903 Angstrom)
    assert units.convert(1.0, "polarization", "e/bohr²", "C/m²") == pytest.approx(E_C / 0.529177210903e-10 ** 2)
    # a piezoelectric stress constant keeps its one unit
    assert units.info("piezo_e_xx_c_m2")["dim"] != "polarization"


# the property categories at this package's base (a319470f9), written out: they are only ever appended
BASE_CATEGORIES = ('lattice', 'structural', 'crystallographic', 'energy', 'electronic', 'band_structure',
                   'density_of_states', 'population_analysis', 'optimization', 'frequency', 'thermodynamics',
                   'transport', 'charge_potential', 'orbitals', 'scf_settings', 'computational', 'mechanical',
                   'dynamics')


def test_polarization_is_appended_after_dynamics():
    from mace.utils import property_keys as PK
    assert PK.CATEGORIES[:len(BASE_CATEGORIES)] == BASE_CATEGORIES
    assert PK.CATEGORIES[len(BASE_CATEGORIES)] == "polarization"
    assert PK.CATEGORIES.index("polarization") > PK.CATEGORIES.index("dynamics")


# ------------------------------------------------------------------ 19. detection and classification
@pytest.mark.parametrize("name", ["KNbO3_l1_spolbp", "KNbO3_l1_spolbp_ref", "KNbO3_l1_spolbp_pol"])
def test_decks_and_outputs_classify_as_spolbp(tmp_path, name):
    from mace.utils.calc_detection import calc_type_from_filename, d3_calc_type, deck_records
    from mace.completion_checker import categorize_output_file, determine_completed_subtype
    assert d3_calc_type(deck_records((DATA / f"{name}.d3").read_text(), is_d3=True)) == "SPOLBP"
    out = tmp_path / f"{name}.out"
    shutil.copyfile(DATA / f"{name}.out", out)
    assert determine_completed_subtype(out, out.read_text(errors="replace").splitlines(True)) == "SPOLBP"
    assert categorize_output_file(str(out))[0] == "completespolbp"
    assert calc_type_from_filename(f"{name}.out") == "SPOLBP"


def test_the_polari_and_spolbp_tells_are_apart():
    from mace.codes.crystal.detect import is_polari_output, is_spolbp_output
    polari, third = (DATA / "KNbO3_l1_spolbp_ref.out").read_text(), (DATA / "KNbO3_l1_spolbp.out").read_text()
    assert is_polari_output(polari) and not is_spolbp_output(polari)
    assert is_spolbp_output(third) and not is_polari_output(third)
    scf = lzma.decompress((DATA / "KNbO3_l0_sp.out.xz").read_bytes()).decode()
    assert not is_polari_output(scf) and not is_spolbp_output(scf)


# ------------------------------------------------------------------ 21. KNbO3, the manual's ferroelectric (p. 362)
def _sites(d12_text):
    """element -> fractional coordinates of a .d12's asymmetric unit (a 3D deck: atom lines after the count)."""
    lines = d12_text.split("\n")
    n = int(lines[5])
    sym = {19: "K", 8: "O", 41: "Nb"}
    out = {}
    for l in lines[6:6 + n]:
        z, x, y, zz = l.split()[:4]
        out.setdefault(sym[int(z)], []).append(tuple(round(float(v) % 1.0, 6) for v in (x, y, zz)))
    return out


def _norm(d):
    return {k: sorted(tuple(round(c % 1.0, 6) for c in s) for s in v) for k, v in d.items()}


def test_the_two_structures_are_the_manuals_decks():
    for name, deck, group in (("KNbO3_l0_sp.d12", DECK1, "123"), ("KNbO3_l1_sp.d12", DECK2, "99")):
        text = (DATA / name).read_text()
        lines = text.split("\n")
        assert lines[3] == group and [float(x) for x in lines[4].split()] == list(KNBO3_CELL)
        assert _norm(_sites(text)) == _norm(deck), name


def test_the_knbo3_pair_passes_every_check():
    from mace.codes.crystal.properties.spolbp import pair_problems
    import tempfile
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "tests") as d:
        structure, reference = _pair(Path(d))
        assert pair_problems(structure, reference) == []


def test_knbo3_is_polarized_along_its_fourfold_axis_only():
    """Deck 2 keeps the fourfold axis along z (P4mm): Px and Py vanish within the printed precision (6 decimals);
    Pz is below half its quantum, so no quantum is to be taken off (comment 7)."""
    from mace.codes.crystal.properties.spolbp import read_spolbp
    got = read_spolbp(text=(DATA / "KNbO3_l1_spolbp.out").read_text())
    px, py, pz = got["polarization"]
    assert abs(px) < 5e-7 and abs(py) < 5e-7 and pz > 0
    assert abs(pz) < 0.5 * got["quantum"][2] and not any(got["beyond_half_quantum"])


# ------------------------------------------------------------------ 20. the routes: GUI Setup, MCP, a plan, the engine
def _cli_decks(tmp_path, *extra, tag="cli"):
    d = tmp_path / tag
    d.mkdir()
    _pair(d)
    r = _opt2d3(d, "--reference", "KNbO3_l0_sp.out", *extra)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return {p.name: p.read_text() for p in d.glob("*.d3")}


def _gui_setup(src, out, answers, tag):
    import pickle
    from mace.gui import setup as S
    cache = {}
    return S.run_setup(S.Request({"answers": answers, "patches": {}, "preview": True}), "opt2d3", "SPOLBP",
                       src.parent / f"w_{tag}", out, out.name, ("t", "SPOLBP", tag),
                       lambda k: cache.get(pickle.dumps(k)), lambda k, v, n: cache.__setitem__(pickle.dumps(k), v))


def test_gui_setup_writes_the_cli_decks_from_the_reference_row(tmp_path):
    from mace.gui import setup as S
    src = tmp_path / "src"
    src.mkdir()
    structure, _ = _pair(src)
    r = _gui_setup(src, structure, {}, "none")
    assert not r["decks"] and "SPOLBP needs a reference" in r["refused"]
    # the form keeps the reference row to fill, with one sentence asking for it (SF1 row 5); the CLI's reason stays
    # the refusal (above)
    assert "spolbp_reference" in {f["id"] for f in r["form"]}
    assert r["problems"][0]["field"] == "spolbp_reference" and r["problems"][0]["message"] == S.SPOLBP_CHOOSE
    r = _gui_setup(src, structure, {"spolbp_reference": "KNbO3_l0_sp.out"}, "ref")
    assert {d["name"]: d["text"] for d in r["decks"]} == _cli_decks(tmp_path)
    rows = {f["id"]: f for f in r["form"]}
    assert rows["spolbp_reference"]["section"] == "SPOLBP" and rows["spolbp_mesh"]["section"] == "SPOLBP"
    with pytest.raises(S.SetupError, match="an SCF output inside the served folder"):
        _gui_setup(src, structure, {"spolbp_reference": "../elsewhere.out"}, "out")


def test_mcp_takes_the_reference_and_returns_the_cli_decks(tmp_path):
    from test_mcp_server import Client
    root = tmp_path / "root"
    root.mkdir()
    _pair(root)
    c = Client(root, "--transport", "builtin")
    c.initialize()
    try:
        cfg = json.loads((REPO_ROOT / "mace/codes/crystal/d3/example_configs/spolbp_default.json").read_text())
        got = c.call("setup_d3_preview", {"output_file": "KNbO3_l1_sp.out", "calc_type": "SPOLBP", "config": cfg,
                                          "reference": "KNbO3_l0_sp.out"})
        assert not got["isError"], got["content"][0]["text"]
        assert {d["name"]: d["text"] for d in got["structuredContent"]["decks"]} == _cli_decks(tmp_path)
    finally:
        assert c.close() == 0


def test_a_plan_step_names_its_reference_and_writes_the_cli_decks(tmp_path):
    from mace.codes.crystal.d3 import d3_config
    from mace.workflow.spec import validate_spec
    decks = tmp_path / "decks"
    decks.mkdir()
    shutil.copyfile(DATA / "KNbO3_l1_sp.d12", decks / "KNbO3_l1.d12")
    conf = dict(d3_config.get_default_d3_config("SPOLBP"), reference="ref/KNbO3_l0_sp.out")
    raw = {"version": 1, "inputs": {"type": "d12", "files": ["decks/KNbO3_l1.d12"]}, "sequence": ["SP", "SPOLBP"],
           "steps": {"SPOLBP_2": {"overrides": {"d3_config": conf}}}}
    assert validate_spec(raw, tmp_path)["sequence"] == ["SP", "SPOLBP"]
    (tmp_path / "spec.json").write_text(json.dumps(raw))
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", "spec.json", "--write-plan",
                        "--json"], cwd=tmp_path, capture_output=True, text=True, timeout=170)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    plan = json.loads(sorted(tmp_path.rglob("workflow_plan*.json"))[-1].read_text())
    step = plan["step_configurations"]["SPOLBP_2"]
    assert step["d3_config"]["reference"] == "ref/KNbO3_l0_sp.out"
    # the engine reads the reference relative to the workflow's folder, then opt2d3 writes the CLI's decks
    from mace.workflow.engine import WorkflowEngine
    eng = WorkflowEngine.__new__(WorkflowEngine)
    eng.base_work_dir = tmp_path
    (tmp_path / "ref").mkdir()
    _pair(tmp_path / "ref")
    cfg = tmp_path / "engine.json"
    cfg.write_text(json.dumps({"version": "1.0", "type": "d3_configuration", "calculation_type": "SPOLBP",
                               "configuration": step["d3_config"]}))
    ref = eng._spolbp_reference_of(cfg)
    assert ref == (tmp_path / "ref" / "KNbO3_l0_sp.out").resolve()
    d = tmp_path / "eng"
    d.mkdir()
    _pair(d)
    r = _opt2d3(d, "--config-file", str(cfg), "--reference", str(ref), "--non-interactive")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert {p.name: p.read_text() for p in d.glob("*.d3")} == _cli_decks(tmp_path, tag="cli2")


class _Db:
    """The calculation rows the engine reads and writes for SPOLBP's sub-steps."""
    def __init__(self, rows):
        self.rows = rows

    def get_calculations_by_status(self, material_id=None):
        return [r for r in self.rows if r["material_id"] == material_id]

    def update_calculation_settings(self, calc_id, settings, merge=True):
        row = next(r for r in self.rows if r["calc_id"] == calc_id)
        row["settings_json"] = json.dumps({**json.loads(row.get("settings_json") or "{}"), **settings})


def test_the_engine_submits_spolbp_after_both_polari_runs(tmp_path):
    from mace.workflow.engine import WorkflowEngine
    main = _three(tmp_path)
    part = lambda p, s: {"calc_id": p, "material_id": "x", "calc_type": "SPOLBP", "status": s,
                         "input_file": str(tmp_path / f"x_spolbp_{p}.d3"), "prerequisite_calc_id": "sp1",
                         "settings_json": json.dumps({"spolbp_part": p, "spolbp_main_deck": str(main)})}
    db = _Db([part("ref", "completed"), part("pol", "running")])
    eng = WorkflowEngine.__new__(WorkflowEngine)
    eng.db = db
    submitted = []

    def submit(material_id, calc_type, deck, work_dir, parent):
        submitted.append((calc_type, Path(deck).name, parent))
        db.rows.append({"calc_id": "main", "material_id": material_id, "calc_type": calc_type, "status": "submitted",
                        "input_file": str(deck), "settings_json": "{}"})
        return "main"
    eng._create_and_submit_d3_calculation = submit
    settings = json.loads(db.rows[0]["settings_json"])
    assert eng._spolbp_after_part(db.rows[0], settings) == [] and not submitted        # the other is running
    db.rows[1]["status"] = "completed"
    assert eng._spolbp_after_part(db.rows[1], settings) == [] and not submitted        # no unit 27 came back
    (tmp_path / "x_spolbp_ref.f27").write_text("r")
    (tmp_path / "x_spolbp_pol.f27").write_text("p")
    assert eng._spolbp_after_part(db.rows[1], settings) == ["main"]
    assert submitted == [("SPOLBP", "x_spolbp.d3", "sp1")]
    assert (tmp_path / "x_spolbp.f28").read_text() == "r" and (tmp_path / "x_spolbp.f29").read_text() == "p"
    assert json.loads(db.rows[-1]["settings_json"])["spolbp_part"] == "main"
    assert eng._spolbp_after_part(db.rows[0], settings) == [] and len(submitted) == 1  # once


# ------------------------------------------------------------------ the example suite's SPOLBP cells (D-8: 0D to 3D)
SUITE = REPO_ROOT / "examples" / "suite"
BOHR_M = 0.529177210903e-10          # m (CODATA 2018)


def _suite_text(rel):
    p = SUITE / rel
    return p.read_text() if p.is_file() else lzma.decompress((SUITE / (rel + ".xz")).read_bytes()).decode()


@pytest.mark.parametrize("cell, stem, volume", [
    # CRYSTAL's V for the polarization: the cell's volume in 3D; the area times 1 bohr (2D), the length times
    # 1 bohr² (1D), 1 bohr³ (0D): computed here from the printed lattice and the bohr
    ("2-dense-3d/diamond", "diamond_disp", None),
    ("3-slab-2d/hBN", "hBN_disp", "area"),
    ("4-polymer-1d/polyacetylene", "polyacetylene_disp", "length"),
    ("5-molecule-0d/EC", "EC_disp", "molecule"),
])
def test_the_suite_cells_read_and_crystals_volume_by_dimensionality(cell, stem, volume):
    from mace.codes.crystal.properties.spolbp import read_spolbp
    got = read_spolbp(text=_suite_text(f"{cell}/SPOLBP/{stem}_spolbp.out"))
    c = got["cell"]
    b = BOHR_M * 1e10
    if volume == "area":
        assert c["volume"] == pytest.approx(c["a"] * c["b"] * math.sin(math.radians(c["gamma"])) * b, rel=1e-5)
    elif volume == "length":
        assert c["volume"] == pytest.approx(c["a"] * b * b, rel=1e-4)
    elif volume == "molecule":
        assert c["volume"] == pytest.approx(b ** 3, rel=1e-4) and got["quantum"] == [None, None, None]
    if stem == "diamond_disp":
        assert got["polarization"] == [0.0, 0.0, 0.0]          # diamond's Born effective charges vanish


def test_a_molecules_polarization_is_its_dipole_change():
    """0D: P times CRYSTAL's 1 bohr³ is the change of the dipole moment; the independent source is the two SCF
    outputs' own "DIPOLE MOMENT ALONG NON PERIODIC DIRECTIONS" (a.u., e bohr): the same modulus within 0.5 %, the
    opposite sign."""
    from mace.codes.crystal.properties.spolbp import read_spolbp

    def dipole(rel):
        m = re.search(r"DIPOLE MOMENT ALONG NON PERIODIC DIRECTIONS:\s*\n\s*::: A\.U\.\s+\(X\)\s*(\S+)\s+\(Y\)\s*(\S+)"
                      r"\s+\(Z\)\s*(\S+)", _suite_text(rel))
        return [float(x) for x in m.groups()]
    p = read_spolbp(text=_suite_text("5-molecule-0d/EC/SPOLBP/EC_disp_spolbp.out"))["polarization"]
    e_bohr2 = E_C / BOHR_M ** 2                                 # C/m² per e/bohr²
    mine = [x / e_bohr2 for x in p]                             # e bohr (times 1 bohr³)
    d = [b - a for a, b in zip(dipole("5-molecule-0d/EC/SPOLBP/EC_ref_sp.out"),
                               dipole("5-molecule-0d/EC/SPOLBP/EC_disp_sp.out"))]
    assert math.hypot(*mine) == pytest.approx(math.hypot(*d), rel=5e-3)
    assert all(x * y < 0 for x, y in zip(mine, d))


def test_the_suite_knbo3_cell_is_the_hand_chains_result():
    """MACE's own route (opt2d3's decks, mace run's chain) gave the result of the step-0 chain by hand."""
    from mace.codes.crystal.properties.spolbp import read_spolbp
    got = read_spolbp(text=_suite_text("2-dense-3d/KNbO3/SPOLBP/KNbO3_l1_spolbp.out"))
    assert got["polarization"] == read_spolbp(text=(DATA / "KNbO3_l1_spolbp.out").read_text())["polarization"]
    for part in ("ref", "pol", ""):
        name = f"KNbO3_l1_spolbp{'_' + part if part else ''}.d3"
        assert _suite_text(f"2-dense-3d/KNbO3/SPOLBP/{name}").rstrip("\n") == (DATA / name).read_text().rstrip("\n")
