"""CRYSTAL follow-ups keep the parent's PPAN and gCP, Eckart's "No" is written, CRY-KW1's questions are asked only
where their answer is written, opt-in dispersion forms are named, saved HF configs say what they read, and the
workflow's copy of a fully named deck keeps its material.

The CLI runs as a subprocess through mace_cli (an explicit cwd and an isolated site file), answered by
mace/gui/answer_driver.py (each question by a regular expression, Enter for the rest), as test_cry_kw1_a.py does.
The parent is the committed B3LYP-D3 diamond tests/data/existing_calcs/dia_opt.{out,d12} (FULLOPTG, PPAN), the
corpus's test/OPT/1_dia_opt_rev1 deck.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
PARENT = REPO_ROOT / "tests" / "data" / "existing_calcs"
CUSTOM = {"match": r"use these exact settings for the new calculation", "answer": "n"}


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1",
               MPLBACKEND="Agg")
    return env


def _drive(tmp_path, args, rules, ok=True):
    """mace_cli ARGS answered by RULES (the first match wins), Enter for any other question: (questions, log)."""
    spec = tmp_path / "rules.json"
    spec.write_text(json.dumps({"rules": rules, "known": [r"[\s\S]"]}))
    transcript = tmp_path / "transcript.json"
    run = subprocess.run([sys.executable, str(DRIVER), str(spec), str(transcript), str(MACE_CLI), *args],
                         cwd=tmp_path, env=_env(tmp_path), capture_output=True, text=True, timeout=300)
    record = json.loads(transcript.read_text()) if transcript.exists() else {}
    assert not record.get("error"), (record.get("error"), (run.stdout + run.stderr)[-3000:])
    if ok:
        assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    return record.get("questions") or [], run.stdout + run.stderr


def _cli(tmp_path, *args):
    run = subprocess.run([sys.executable, str(MACE_CLI), *args], cwd=tmp_path, env=_env(tmp_path),
                         capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    return run.stdout + run.stderr


def _asked(questions, pattern):
    return [q for q in questions if re.search(pattern, q.get("question", "") + q.get("prompt", ""), re.I | re.S)]


def _parent(tmp_path, edit=lambda lines: lines, out=True):
    """dia_opt.d12 (edited) beside dia_opt.out in tmp_path."""
    if out:
        shutil.copy(PARENT / "dia_opt.out", tmp_path)
    lines = (PARENT / "dia_opt.d12").read_text().splitlines()
    (tmp_path / "dia_opt.d12").write_text("\n".join(edit(lines)) + "\n")


def _child(tmp_path, parent="dia_opt.d12"):
    new = [p for p in tmp_path.glob("*.d12") if p.name != parent]
    assert len(new) == 1, [p.name for p in tmp_path.glob("*.d12")]
    return new[0]


def _records(path):
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def _without(word):
    return lambda lines: [ln for ln in lines if ln.strip() != word]


# ------------------------------------------------------------------ 1. PPAN follows a parent deck (F1-71)

def test_a_parent_deck_without_ppan_gives_a_follow_up_without_ppan(tmp_path):
    # the probe that found it: dia_opt.d12 with its PPAN line (the deck's last SCF record) removed
    _parent(tmp_path, _without("PPAN"))
    _cli(tmp_path, "opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--calc-type", "SP",
         "--non-interactive")
    assert "PPAN" not in _records(_child(tmp_path))
    assert _records(_child(tmp_path))[-3:] == ["HISTDIIS", "100", "END"]


def test_a_parent_deck_with_ppan_an_output_alone_and_a_deck_alone_keep_ppan(tmp_path):
    for name, args in (("deck", ("--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12")),
                       ("out", ("--out-file", "dia_opt.out")), ("alone", ("--d12-file", "dia_opt.d12"))):
        d = tmp_path / name
        d.mkdir()
        if name == "out":
            shutil.copy(PARENT / "dia_opt.out", d)
        else:
            _parent(d, out=name == "deck")
        _cli(d, "opt2d12", *args, "--calc-type", "SP", "--non-interactive")
        new = [p for p in d.glob("*.d12") if p.name != "dia_opt.d12"]
        assert len(new) == 1 and _records(new[0])[-2:] == ["PPAN", "END"], name


def test_a_mulpopan_parent_deck_gives_a_follow_up_with_ppan(tmp_path):
    # CRYSTAL23 manual p. 122: "PPAN/MULPOPAN - Mulliken Population Analysis", one keyword under two names
    _parent(tmp_path, lambda lines: ["MULPOPAN" if ln.strip() == "PPAN" else ln for ln in lines])
    _cli(tmp_path, "opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--calc-type", "SP",
         "--non-interactive")
    assert _records(_child(tmp_path))[-2:] == ["PPAN", "END"]


def test_the_ppan_question_defaults_to_the_parent_decks(tmp_path):
    _parent(tmp_path, _without("PPAN"))
    questions, log = _drive(tmp_path, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12",
                                       "--calc-type", "SP"],
                            [CUSTOM, {"match": r"Use these current advanced settings", "answer": "n"},
                             {"match": r"Change advanced electronic", "answer": "y"}])
    ppan = _asked(questions, r"Enable PPAN")
    assert ppan and ppan[0]["prompt"].rstrip().endswith("[y/N]"), [q["prompt"] for q in questions]
    assert "PPAN" not in _records(_child(tmp_path))


def test_the_summary_says_the_parents_ppan(tmp_path):
    _parent(tmp_path, _without("PPAN"))
    questions, log = _drive(tmp_path, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12",
                                       "--calc-type", "SP"], [CUSTOM])
    assert "PPAN: No (Mulliken population analysis)" in log
    assert "PPAN" not in _records(_child(tmp_path))


def test_a_config_without_ppan_follows_the_parent_deck(tmp_path):
    _parent(tmp_path, _without("PPAN"))
    (tmp_path / "c.json").write_text(json.dumps(
        {"version": "1.0", "type": "d12_configuration",
         "configuration": {"calculation_type": "SP", "scf_settings": {"maxcycle": 800, "fmixing": 30}}}))
    _cli(tmp_path, "opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--config-file", "c.json")
    assert "PPAN" not in _records(_child(tmp_path))


# ------------------------------------------------------------------ 2. Eckart's answer is written (F1-72)
# FREQCALC: "ECKART ... [default]" (CRYSTAL23 manual p. 215), "NOECKART Eckart conditions not imposed to the
# Hessian" (p. 217)
ADVANCED_FREQ = {"match": r"Configure advanced frequency settings", "answer": "y"}
ECKART_Q = r"Apply Eckart conditions"


def _freq(tmp_path, rules, d12_alone=False):
    args = ["--d12-file", "p.d12"] if d12_alone else ["--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12"]
    questions, _ = _drive(tmp_path, ["opt2d12", *args, "--calc-type", "FREQ"], [CUSTOM, ADVANCED_FREQ, *rules])
    deck = _records(_child(tmp_path, "p.d12" if d12_alone else "dia_opt.d12"))
    return questions, deck[deck.index("FREQCALC"):deck.index("ENDFREQ") + 1]


def test_no_at_eckart_writes_noeckart_inside_freqcalc(tmp_path):
    _parent(tmp_path)
    questions, block = _freq(tmp_path, [{"match": ECKART_Q, "answer": "n"}])
    assert _asked(questions, ECKART_Q)[0]["prompt"].rstrip().endswith("[Y/n]")
    assert "NOECKART" in block


def test_enter_at_eckart_writes_no_noeckart(tmp_path):
    _parent(tmp_path)
    questions, block = _freq(tmp_path, [])
    assert _asked(questions, ECKART_Q) and "NOECKART" not in block


def test_a_follow_up_of_a_noeckart_deck_defaults_to_no(tmp_path):
    _parent(tmp_path)
    _freq(tmp_path, [{"match": ECKART_Q, "answer": "n"}])
    follow = tmp_path / "follow"
    follow.mkdir()
    shutil.copy(_child(tmp_path), follow / "p.d12")
    questions, block = _freq(follow, [], d12_alone=True)
    assert _asked(questions, ECKART_Q)[0]["prompt"].rstrip().endswith("[y/N]")
    assert "NOECKART" in block


# ------------------------------------------------------------------ 3. CRY-KW1's questions where they are written
PRESSURE_Q = r"Target pressure \(GPa, 0 = none\)"
FRAGMENT_Q = r"Keep some atoms fixed \(FRAGMENT\)"


def _with_cvolopt(lines):
    i = lines.index("FULLOPTG")
    return lines[:i + 1] + ["CVOLOPT"] + lines[i + 1:]


def test_a_kept_cvolopt_asks_no_target_pressure(tmp_path):
    """The writer keeps a parent's CVOLOPT (constant volume) while the type is its own and writes no EXTPRESS
    under it (d12_calc_basic.write_optimization_section): the pressure is not asked there."""
    _parent(tmp_path, _with_cvolopt)
    questions, _ = _drive(tmp_path, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12",
                                     "--calc-type", "OPT"], [CUSTOM])
    assert not _asked(questions, PRESSURE_Q)
    deck = _records(_child(tmp_path))
    assert deck[deck.index("OPTGEOM"):deck.index("OPTGEOM") + 3] == ["OPTGEOM", "FULLOPTG", "CVOLOPT"]
    # another type drops the modifier: the pressure is asked again
    other = tmp_path / "other"
    other.mkdir()
    _parent(other, _with_cvolopt)
    questions, _ = _drive(other, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12",
                                  "--calc-type", "OPT"], [CUSTOM, {"match": r"Select optimization type",
                                                                   "answer": "2"}])
    assert _asked(questions, PRESSURE_Q)


def test_the_gui_follow_up_of_a_kept_cvolopt_has_no_target_pressure_row(tmp_path):
    from mace.gui import setup as S
    d = tmp_path / "src"
    d.mkdir()
    _parent(d, _with_cvolopt)
    store = {}
    r = S.run_setup(S.Request({"answers": {}, "patches": {}, "preview": True, "json_text": None}), "opt2d12", "OPT",
                    tmp_path / "w", d / "dia_opt.out", "dia_opt.out", S.source_key("opt2d12", d / "dia_opt.out"),
                    lambda k: store.get(json.dumps(k, default=str)),
                    lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v), None, schema_info=S.schema())
    assert "target_pressure" not in {f["id"] for f in r["form"]}


def _with_gcpauto(lines):
    i = lines.index("ENDDFT")
    return lines[:i + 1] + ["GCPAUTO"] + lines[i + 1:]


def test_a_gcpauto_parent_moved_to_pbe0_on_pob_tzvp_defaults_to_gcpauto(tmp_path):
    """POB-TZVP is in CRYSTAL23's gCP table for hybrid functionals (manual p. 155; d12_constants.GCP_BASES)."""
    _parent(tmp_path, _with_gcpauto)
    rules = [CUSTOM, {"match": r"Select Hybrid functional", "choose": "PBE0"},
             {"match": r"Keep the basis set from the original", "answer": "n"},
             {"match": r"Select basis set type", "answer": "2", "once": True},
             {"match": r"Select internal basis set", "choose": "POB-TZVP"}]
    questions, _ = _drive(tmp_path, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12",
                                     "--calc-type", "SP"], rules)
    gcp = _asked(questions, r"Select gCP correction")
    assert gcp and "(default: 2)" in gcp[0]["prompt"]
    deck = _records(_child(tmp_path))
    assert deck[deck.index("ENDDFT") + 1] == "GCPAUTO" and deck[deck.index("BASISSET") + 1] == "POB-TZVP"


def test_a_gcpauto_parent_on_a_basis_without_gcp_parameters_defaults_to_none(tmp_path):
    """POB-TZVP-REV2 is not in the table (CRYSTAL23: "gCP BASIS NOT KNOWN", d12_constants.gcp_refusal)."""
    _parent(tmp_path, _with_gcpauto)
    rules = [CUSTOM, {"match": r"Select Hybrid functional", "choose": "PBE0"},
             {"match": r"Keep the basis set from the original", "answer": "n"},
             {"match": r"Select basis set type", "answer": "2", "once": True},
             {"match": r"Select internal basis set", "choose": "POB-TZVP-REV2"}]
    questions, _ = _drive(tmp_path, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12",
                                     "--calc-type", "SP"], rules)
    assert "(default: 1)" in _asked(questions, r"Select gCP correction")[0]["prompt"]
    assert "GCPAUTO" not in _records(_child(tmp_path))


# mace convert, one structure: a slab or chain in a layer or rod group other than 1 is not asked fixed atoms
P1_CHAIN = """data_chain
_symmetry_space_group_name_H-M 'P -1'
_symmetry_Int_Tables_number 2
_cell_length_a 2.5
_cell_length_b 10.0
_cell_length_c 10.0
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
-x,-y,-z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.25 0.53 0.52
"""


def _convert(tmp_path, cif_text, dimension, ok=True):
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    (tmp_path / "cif").mkdir()
    (tmp_path / "cif" / "s.cif").write_text(cif_text)
    rules = [{"match": r"use these default settings\?", "answer": "n", "once": True},
             {"match": r"Select system dimensionality", "answer": dimension}]
    return _drive(tmp_path, ["convert", "--no-banner", "--cif_dir", "cif", "--output_dir", "out"], rules, ok=ok)


def test_a_symmetrized_slab_is_not_asked_fixed_atoms(tmp_path):
    """hBN's CIF (P-6m2, 187) as a slab is written in layer group 78 (LAYER_GROUP_FROM_SPACEGROUP), whose full atom
    list MACE cannot number before the run (NewCifToD12.deck_orbit_sizes)."""
    cif = (REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "structure" / "hBN.cif").read_text()
    questions, log = _convert(tmp_path, cif, "2", ok=False)
    assert not _asked(questions, FRAGMENT_Q)
    assert "Fixed atoms (FRAGMENT) are not asked: fixed atoms are numbered on CRYSTAL's full atom list" in log
    assert "not this layer group 78" in log


def test_a_symmetric_chain_is_not_asked_fixed_atoms(tmp_path):
    """A P-1 chain (space group 2) is written in rod group 2 (ROD_GROUP_FROM_SPACEGROUP)."""
    questions, log = _convert(tmp_path, P1_CHAIN, "3", ok=False)
    assert not _asked(questions, FRAGMENT_Q)
    assert "not this rod group 2" in log


def test_a_slab_in_p1_and_a_bulk_cif_are_asked_fixed_atoms(tmp_path):
    # P1 (the symmetry menu's 3) writes the slab in layer group 1; the 3D diamond is numbered by its orbits
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    for name, cif, rules in (
            ("hbn", "examples/suite/3-slab-2d/hBN/structure/hBN.cif",
             [{"match": r"Select system dimensionality", "answer": "2"},
              {"match": r"use these default symmetry settings\?", "answer": "n"},
              {"match": r"Select symmetry handling", "answer": "3"}]),
            ("dia", "tests/data/1_dia_opt_BULK_OPTGEOM_symm.cif", [])):
        d = tmp_path / name
        (d / "cif").mkdir(parents=True)
        shutil.copy(REPO_ROOT / cif, d / "cif")
        questions, log = _drive(d, ["convert", "--no-banner", "--cif_dir", "cif", "--output_dir", "out"],
                                [{"match": r"use these default settings\?", "answer": "n", "once": True}, *rules])
        assert _asked(questions, FRAGMENT_Q), name
        assert "are not asked" not in log


# ------------------------------------------------------------------ 4. an opt-in dispersion form is named (F1-75)

def test_the_name_tags_are_qes():
    from mace.codes.crystal.d12.d12_constants import DISPERSION_FORMS, dispersion_name
    from mace.codes.qe.naming import DISPERSION_SUFFIX
    for form in DISPERSION_FORMS:
        assert dispersion_name("PBE0", form) == "PBE0" + DISPERSION_SUFFIX[form]
    assert dispersion_name("B3LYP", None) == "B3LYP-D3"
    assert dispersion_name("B3LYP-D3", "D3BJ") == "B3LYP-D3"
    assert dispersion_name("B3LYP-D3", "D2") == "B3LYP-D2"
    assert dispersion_name("wB97X-D3", None) == "wB97X-D3"


@pytest.mark.parametrize("form, tag", [("D2", "-D2"), ("D3(zero)", "-D3ZERO"), ("D3(BJ) + three-body", "-D3-3B"),
                                       ("D3(BJ)", "-D3")])
def test_a_convert_deck_names_its_dispersion_form(tmp_path, form, tag):
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    (tmp_path / "cif").mkdir()
    shutil.copy(REPO_ROOT / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif", tmp_path / "cif")
    _drive(tmp_path, ["convert", "--no-banner", "--cif_dir", "cif", "--output_dir", "out"],
           [{"match": r"use these default settings\?", "answer": "n", "once": True},
            {"match": r"Select Hybrid functional", "choose": "B3LYP"},
            {"match": r"default advanced settings", "answer": "n"},
            {"match": r"Select dispersion form", "choose": form}])
    decks = list((tmp_path / "out").glob("*.d12"))
    assert [d.name for d in decks] == [f"1_dia_opt_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_B3LYP{tag}_POB-TZVP-REV2.d12"]
    from mace.database.materials import create_material_id_from_file
    # the same material as the default name's (materials.db's id reads past the dispersion tag)
    assert create_material_id_from_file(decks[0].name) == create_material_id_from_file(
        "1_dia_opt_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_B3LYP-D3_POB-TZVP-REV2.d12")


def _d2(lines):
    # the parent's D3(BJ) keyword written as the D2 form: B3LYP / ENDDFT / DFTD3 / VERSION / 2 / END (manual p. 152)
    lines = ["B3LYP" if ln == "B3LYP-D3" else ln for ln in lines]
    i = lines.index("ENDDFT")
    return lines[:i + 1] + ["DFTD3", "VERSION", "2", "END"] + lines[i + 1:]


def test_an_opt2d12_follow_up_of_a_d2_deck_is_named_d2(tmp_path):
    _parent(tmp_path, _d2)
    _cli(tmp_path, "opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--calc-type", "SP",
         "--non-interactive")
    child = _child(tmp_path)
    assert child.name == "dia_opt_sp_B3LYP-D2_optimized.d12"
    deck = _records(child)
    assert deck[deck.index("ENDDFT") + 1:deck.index("ENDDFT") + 5] == ["DFTD3", "VERSION", "2", "END"]


def test_an_opt2d12_follow_up_of_a_d3bj_deck_keeps_its_name(tmp_path):
    _parent(tmp_path)
    _cli(tmp_path, "opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--calc-type", "SP",
         "--non-interactive")
    assert _child(tmp_path).name == "dia_opt_sp_B3LYP-D3_optimized.d12"


# ------------------------------------------------------------------ 5. a saved HF config follows the spin (F1-77)
# Marcus, 2026-11-12, "Q-HF b": an options file with "method": "HF" and neither RHF nor UHF follows spin polarization,
# UHF when it is on; RHF is CRYSTAL's default Hamiltonian, UHF its keyword (CRYSTAL23 manual p. 131)
HF_NOTE = "the options file names HF without RHF or UHF: {}, as spin polarization is {} (1.1.6 read RHF)"


@pytest.mark.parametrize("config, uhf, note", [
    ({"method": "HF"}, True, HF_NOTE.format("UHF", "on")),                        # the parent's SPIN
    ({"method": "HF", "spin_polarized": False}, False, HF_NOTE.format("RHF", "off")),
    ({"method": "HF", "hf_method": "UHF"}, True, None),
    ({"method": "HF", "functional": "RHF"}, False, None)])
def test_an_hf_config_without_rhf_or_uhf_follows_the_spin(tmp_path, config, uhf, note):
    _parent(tmp_path)                       # dia_opt.d12 is spin-polarized (SPIN)
    (tmp_path / "c.json").write_text(json.dumps({"version": "1.0", "type": "d12_configuration",
                                                 "configuration": {"calculation_type": "SP", **config}}))
    log = _cli(tmp_path, "opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--config-file",
               "c.json")
    assert (note in log) if note else ("names HF without RHF or UHF" not in log), log[-2000:]
    deck = _records(_child(tmp_path))
    # a Hartree-Fock deck has no DFT block; UHF is written, RHF (the default) is not; SPIN is DFT's keyword
    assert "DFT" not in deck and "SPIN" not in deck and ("UHF" in deck) == uhf


@pytest.mark.parametrize("spin, method", [(True, "UHF"), (False, "RHF"), (None, "RHF")])
def test_mace_convert_reads_the_same_file_the_same_way(capsys, spin, method):
    from mace.codes.crystal.d12.d12_config import config_to_cif_options
    base = {"calculation_type": "SP", "method": "HF", "basis_set": "POB-TZVP-REV2"}
    options = config_to_cif_options(dict(base, **({} if spin is None else {"spin_polarized": spin})))
    # an options file without spin_polarized is closed shell (config_to_cif_options' is_spin_polarized default)
    assert options["hf_method"] == method
    assert HF_NOTE.format(method, "on" if spin else "off") in capsys.readouterr().out
    config_to_cif_options(dict(base, hf_method="UHF"))
    assert "names HF without RHF or UHF" not in capsys.readouterr().out


# ------------------------------------------------------------------ 6. the workflow's copy name (F1-81)

def test_the_workflow_copy_of_a_fully_named_deck_keeps_its_material():
    """materials.db's id for <material>_dft_crys_... is the material (mace.core.naming.parse_name); the copy
    the planner submits is <material>_opt.d12, so both are one material. Other names keep the 1.1.6 rule
    (tests/data/listed_changes/P4-deck-copy.json)."""
    from listed_p4_caller_fixes import copy_step
    from mace.database.materials import create_material_id_from_file
    got = copy_step("MoS2-2H_dft_crys_sp_PBE-D3_pobTZVPrev2.d12\tone\nmat_dft_crys_opt_HSE06_pobTZVPrev2.d12\ttwo\n"
                    "1_dia_opt_BULK_OPTGEOM.d12\tthree")
    assert got["files"] == ["1_dia_opt_opt.d12", "MoS2-2H_opt.d12", "mat_opt.d12"]
    assert [create_material_id_from_file(n) for n in ("MoS2-2H_dft_crys_sp_PBE-D3_pobTZVPrev2.d12",
                                                      "MoS2-2H_opt.d12")] == ["MoS2-2H", "MoS2-2H"]


# ------------------------------------------------------------------ 7. the static prompt list (F1-80)

def test_the_prompt_list_shows_the_no_parent_default_of_a_parent_default():
    """MAXTRADIUS and FRAGMENT default to the parent's (\"yes\" if parent_... else \"no\"); a deck without a parent
    shows [y/N], as the live prompt does (d12_calc_basic: yes_no_prompt(..., "no"))."""
    sys.path.insert(0, str(REPO_ROOT / "tests" / "gui"))
    import cli_prompts as CP
    texts = {p.prompt.strip() for p in CP.prompts("Crystal_d12/d12_calc_basic.py") if p.prompt}
    assert "Set maximum step size (MAXTRADIUS) for geometry optimization? [y/N]" in texts, sorted(texts)
    assert "Keep some atoms fixed (FRAGMENT)? [y/N]" in texts, sorted(texts)


def test_a_parent_following_default_that_is_true_without_a_parent_shows_yes():
    """The main D3 question (d12_interactive's functional menu) defaults to "yes" if parent_d3 else "no", with
    parent_d3 = (not from_parent or ...): a deck without a parent is asked [Y/n], the live prompt (golden item 9,
    cif2d12-SP@survey/questions.txt:230, "Add D3 dispersion correction to HSE06? [Y/n]"). The two replacement-functional D3 questions
    read parent_d3 = bool(options.get("dispersion")) and stay [y/N]."""
    sys.path.insert(0, str(REPO_ROOT / "tests" / "gui"))
    import cli_prompts as CP
    d3 = [p for p in CP.prompts("Crystal_d12/d12_interactive.py") if p.prompt and "D3 dispersion correction" in p.prompt]
    assert [p.prompt.strip()[-5:] for p in d3] == ["[y/N]", "[y/N]", "[Y/n]"], [(p.line, p.prompt) for p in d3]


def test_a_get_default_that_is_true_without_a_parent_shows_yes():
    """Direct SCF (decision 58) defaults to "yes" if current_scf.get("scf_direct", True) else "no": a deck without a
    parent has no scf_direct, so the fallback True decides and the live prompt is [Y/n] (golden item 9,
    cif2d12-SP@survey/questions.txt:373, "Direct SCF (SCFDIR)? [Y/n]")."""
    sys.path.insert(0, str(REPO_ROOT / "tests" / "gui"))
    import cli_prompts as CP
    scf = [p.prompt.strip() for p in CP.prompts("Crystal_d12/d12_interactive.py") if p.prompt and "(SCFDIR)" in p.prompt]
    assert scf == ["Direct SCF (SCFDIR)? [Y/n]"], scf
