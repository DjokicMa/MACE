"""VER-FIX: the bugs VER-W10 found by running CRYSTAL23 (briefs/W10/VER-W10.handoff.md).

(a) The workflow planner's first-step menus offered HF3C and HFSOL3C as DFT functionals and wrote
    `DFT / HF3C / XLGRID / ENDDFT`, which CRYSTAL23 refuses (KEYWORD HF3C NOT RECOGNIZED; manual
    sec. 5.3.1 p. 158, sec. 5.4.1 p. 162: both belong to a pure HF calculation, closed by END).
(f) Two outputs of different jobs in one folder that resolve to one material: the second was
    skipped as "already recorded" and its properties were stored with calc_id NULL (test/SP,
    4LG_FSI_2x2_ABAB, 125 calculations for 126 outputs).

The decks are written by the real script (NewCifToD12.py --batch, a subprocess) from the
configuration the planner builds; the corpus case runs `mace_cli analyze --extract-properties`.
"""
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import listed_ver_fix as L
from helpers import REPO_ROOT

CORPUS_SP = REPO_ROOT / "test" / "SP"
SP_PAIR = ("4LG_FSI_2x2_ABAB_opt_sp",
           "4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized"
           "_sp_HSESOL3C_optimized")
# the DFT composites as mace convert lists them (d12_constants.FUNCTIONAL_CATEGORIES["3C"]), which the planner's
# advanced menu asks since WF-METHOD
DFT_3C = ["PBEH3C", "HSE3C", "B973C", "PBESOL03C", "HSESOL3C"]


# --- (a) the planner's HF-3c entries ---------------------------------------------------------------

HF3C_ENTRIES = [
    ("basic", "6", "HF3C", "MINIX"),
    ("basic", "7\nHF3C", "HF3C", "MINIX"),
    ("basic", "7\nhfsol3c", "HFSOL3C", "SOLMINIX"),
    # mace convert's menus (WF-METHOD): 1 Hartree-Fock, 2 Composite (3c), then the method
    ("advanced", "1\n2\n1", "HF3C", "MINIX"),
    ("advanced", "1\n2\n2", "HFSOL3C", "SOLMINIX"),
]


@pytest.mark.parametrize("menu,answers,name,basis", HF3C_ENTRIES)
def test_hf3c_entries_return_an_hf_configuration(menu, answers, name, basis):
    cfg = L._config(answers, menu)
    assert cfg["method"] == "HF" and cfg["hf_method"] == name
    assert cfg["basis_set"] == basis and cfg["basis_set_type"] == "INTERNAL"
    assert cfg["use_dispersion"] is False and "dft_functional" not in cfg
    assert cfg["is_spin_polarized"] is True           # the planner's spin default is kept


@pytest.mark.parametrize("menu,answers,name,basis", [HF3C_ENTRIES[0], HF3C_ENTRIES[4]])
def test_hf3c_deck_is_the_manual_form(menu, answers, name, basis):
    pytest.importorskip("ase", reason="NewCifToD12 reads CIFs with ase (absent in CI)")
    # spin on (the planner's default): unrestricted, UHF before the HF-3c block, as opt2d12
    # writes it (seventh round "3 fix")
    assert L.deck_of(answers, menu) == ["BASISSET", basis, "UHF", name, "END"]


def test_hf3c_summary_says_hf(capsys):
    L._config("6", "basic", quiet=False)
    L._config("1\n2\n2", "advanced", quiet=False)
    out = capsys.readouterr().out
    assert "Method: HF (HF3C)" in out and "Method: HF (HFSOL3C)" in out
    assert "DFT/HF3C" not in out and "DFT/HFSOL3C" not in out


def test_dft_3c_category_lists_only_the_dft_composites():
    got = [L._config("2\n5\n%d" % n, "advanced")["dft_functional"] for n in range(1, 6)]
    assert got == DFT_3C
    # the group's default, mace convert's: HSEsol-3c, the keyword HSESOL3C (S-41; WF-METHOD: the first entry)
    assert L._config("2\n5", "advanced")["dft_functional"] == "HSESOL3C"


def test_plain_dft_and_hf_entries_unchanged():
    assert L.planner_choice("1")["dft_functional"] == "HSE06"
    assert L.planner_choice("5")["dft_functional"] == "PBESOLXC"
    cfg = L._config("1", "advanced")
    # plain HF with spin on (the default) is UHF (seventh round "3 fix"; round 74, H1); it was RHF.
    # WF-METHOD: 1 Hartree-Fock, then Enter (Hartree-Fock Methods, UHF)
    assert cfg["method"] == "HF" and cfg["hf_method"] == "UHF"


def test_follow_up_menu_lists_hf_composites_under_hf(monkeypatch, tmp_path):
    import builtins
    from mace.workflow.planner import WorkflowPlanner
    planner = WorkflowPlanner(work_dir=tmp_path)

    from mace.codes.crystal.d12 import menu_nav

    def pick(*path):
        # mace convert's menus (WF-METHOD): the method type, the group, the entry
        answers = iter(path)
        reader = lambda *a, **k: next(answers)                                    # noqa: E731
        monkeypatch.setattr(builtins, "input", reader)
        monkeypatch.setattr(menu_nav, "_REAL_INPUT", reader)
        return planner._select_custom_functional()
    assert [pick("1", "1", str(n)) for n in (1, 2)] + [pick("1", "2", str(n)) for n in (1, 2)] == \
        ["RHF", "UHF", "HF3C", "HFSOL3C"]
    assert [pick("2", "5", str(n)) for n in range(1, 6)] == ["PBEH3C", "HSE3C", "B973C", "PBESOL03C", "HSESOL3C"]


# --- (f) the SP-folder dedup -----------------------------------------------------------------------

OUT_TEXT = ("CRYSTAL run\n == SCF ENDED - CONVERGENCE ON ENERGY      E(AU) -1.0E+00 CYCLES   5\n"
            "    TOTAL CPU TIME =        1.0\n TTTTTT TERMINATION TTTTTT\n")


def test_two_jobs_in_one_folder_are_two_calculations():
    assert L.farm_calculations(OUT_TEXT) == 2
    assert L.farm_calculations(OUT_TEXT, names=("mat_sp.out", "mat_sp.out")) == 1


def test_a_submission_time_guess_still_matches_by_folder(tmp_path, capsys):
    """The executor stores an output name before the job runs; a scanned output of another name
    in that folder is the same calculation (the rule same_workdir was written for)."""
    from mace.database.materials import MaterialDatabase
    from mace.database.populate_completed_jobs import populate_database
    farm = tmp_path / "farm"
    farm.mkdir()
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    db.create_material(material_id="mat", formula="Unknown", space_group=1, dimensionality="CRYSTAL",
                       source_type="d12", source_file="mat.d12")
    calc_id = db.create_calculation(material_id="mat", calc_type="SP2", work_dir=str(farm))
    db.update_calculation_status(calc_id, "submitted", output_file=str(farm / "mat_sp2.out"))  # never written
    out = farm / "mat_sp_HSESOL3C.out"
    out.write_text(OUT_TEXT)
    populate_database([{"material_id": "mat", "calc_type": "SP", "output_file": str(out), "input_file": None,
                        "work_dir": str(farm), "completed": True, "has_termination": True}], db)
    with db._get_connection() as conn:
        rows = conn.execute("SELECT calc_id, status, output_file FROM calculations").fetchall()
    assert [tuple(r) for r in rows] == [(calc_id, "completed", str(out))]


@pytest.mark.skipif(not CORPUS_SP.is_dir(), reason="the test/ corpus is not present")
def test_sp_folder_pair_gives_two_calculations(tmp_path):
    farm = tmp_path / "SP"
    farm.mkdir()
    for stem in SP_PAIR:
        for f in CORPUS_SP.glob(stem + "*"):
            if f.suffix in (".out", ".d12", ".o") and (f.stem == stem or f.name.startswith(stem + "-")):
                (farm / f.name).symlink_to(f)
    assert len(list(farm.glob("*.out"))) == 2
    db = tmp_path / "materials.db"
    env = dict(os.environ, MACE_FOLDER_SETTINGS="none")
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze",
                           "--extract-properties", str(farm), "--db-path", str(db)],
                          capture_output=True, text=True, timeout=600, env=env, cwd=str(tmp_path))
    assert proc.returncode == 0, proc.stdout[-800:] + proc.stderr[-800:]
    with sqlite3.connect(str(db)) as conn:
        outs = sorted(Path(r[0]).name for r in conn.execute("SELECT output_file FROM calculations"))
        orphans = conn.execute("SELECT COUNT(*) FROM properties WHERE calc_id IS NULL").fetchone()[0]
    assert outs == sorted(s + ".out" for s in SP_PAIR)
    assert orphans == 0


# --- (g) the HF-3c / HFsol-3c dispersion label -----------------------------------------------------

# $BASE (c2060029): closest_match of every mace.methods descriptor (and every valid "-D3" variant) onto
# CRYSTAL's own candidates was "identical" with the source's name and dispersion (3c composites also
# drop their basis, which never crosses), and "not_applicable" for these classes CRYSTAL does not run.
BASE_NOT_APPLICABLE = ["EQeq", "GFN-FF", "GFN1-xTB", "GFN2-xTB", "SCC-DFTB", "UFF", "UFF4MOF",
                       "acesuit-mace-mp-0b3-medium", "acesuit-mace-mpa-0-medium", "acesuit-mace-off23-medium",
                       "acesuit-mace-off24-medium", "chgnet-0.3.0", "mattersim-v1.0.0-1m", "mattersim-v1.0.0-5m",
                       "meta-uma-s-1p1", "meta-uma-s-1p2", "orb-v3-conservative-inf-mpa",
                       "orb-v3-conservative-inf-omat", "orbmol-v2"]


def test_hf3c_and_hfsol3c_carry_d3_with_bj_damping():
    from mace.core.methods import dispersion_family
    from mace.methods import descriptor
    for name in ("HF3C", "HFSOL3C"):
        d = descriptor(name)
        assert d.dispersion == "D3BJ" and d.corrections == ("gCP", "SRB") and d.method_class == "hf"
    assert dispersion_family("D3") == dispersion_family("D3BJ") == "D3"


def test_no_ladder_result_moves_on_crystal():
    from mace import codes
    from mace.codes.handoff import _candidates, ladder_data
    from mace.core.methods import closest_match
    from mace.methods import descriptor, descriptors
    caps = codes.get("crystal").capabilities
    sources = list(descriptors()) + [d for d in (descriptor(x.name + "-D3") for x in descriptors()) if d is not None]
    data = ladder_data("crystal", "crystal")
    not_applicable = []
    for s in sources:
        if s.name == "wB97X-D3" or (s.name, s.dispersion) == ("wB97X", "D3BJ"):    # (e), listed
            continue
        m = closest_match(s, _candidates(caps, s), data, supported_dispersion=caps.dispersion,
                          supported_corrections=caps.corrections, child="CRYSTAL")
        if m.step == "not_applicable":
            not_applicable.append(s.name)
            continue
        assert (m.method.name, m.method.dispersion, m.step) == (s.name, s.dispersion, "identical"), s
        assert [(x.part, x.step) for x in m.substitutions] == ([("basis", "dropped")] if s.composite else []), s
    assert sorted(not_applicable) == BASE_NOT_APPLICABLE


# --- (e) wB97X-D3 is CRYSTAL's own functional ------------------------------------------------------

def test_wb97x_d3_is_its_own_functional():
    from mace.methods import canonical_name, descriptor
    from mace.methods import dft
    d = descriptor("wb97x-D3")
    assert (d.method_class, d.name, d.rung, d.dispersion, d.composite) == ("dft", "wB97X-D3", "hybrid", "D3ZERO", None)
    assert canonical_name("wB97X-D3") == dft.canonical_name("WB97X-D3") == "wB97X-D3"
    plain = descriptor("wB97X")
    assert (plain.name, plain.dispersion) == ("wB97X", None)
    assert canonical_name("HSE06-D3") == "HSE06-D3" and descriptor("HSE06-D3").dispersion == "D3BJ"


def test_writer_refuses_d3_on_plain_wb97x():
    pytest.importorskip("ase", reason="NewCifToD12 reads CIFs with ase (absent in CI)")
    assert L.batch_functional("wB97X", use_dispersion=True) == {"exit": 2, "refused": True, "functional": None}
    assert L.batch_functional("wB97X") == {"exit": 0, "refused": False, "functional": "wB97X"}
    assert L.batch_functional("wB97X-D3") == {"exit": 0, "refused": False, "functional": "wB97X-D3"}


def test_crystal_record_still_refuses_d3_on_plain_wb97x():
    from mace import codes
    caps = codes.get("crystal").capabilities
    assert ("D3BJ", "wB97X") in caps.dispersion_limits
