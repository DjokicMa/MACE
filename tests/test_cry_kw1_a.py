"""CRY-KW1 part a: the opt-in CRYSTAL23 keywords of the QE-parity set (round 69 item 3).

SHRINK for a new deck (mace convert's custom route) and EXTPRESS for an optimization are
opt-in: with every new question answered by Enter the decks are byte-equal to the decks the
same walks wrote at 29249609 (round 69: "default behavior in crystal23 should be identifical
to their current behavior"; tests/data/cry_kw1/base/, recorded at 29249609 with these walks).
The CLI runs as a subprocess through mace_cli, answered by mace/gui/answer_driver.py (each
question by a regular expression, Enter for the rest), with an isolated site file.
"""
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT, TEST_DATA

from mace.codes.crystal.d12 import d12_constants as C
from mace.codes.crystal.d12.d12_calc_basic import write_optimization_section
from mace.codes.crystal.d12.d12_input_parser import CrystalInputParser

MACE_CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
BASE = Path(__file__).parent / "data" / "cry_kw1" / "base"
# name: (structure, the dimensionality menu's choice, the P1 symmetry for the slab: CRYSTAL's
# layer group 78 needs the origin on the symmetry element, which a CIF cell corner is not)
STRUCTURES = {
    "dia": ("tests/data/1_dia_opt_BULK_OPTGEOM_symm.cif", "1", False),
    "hbn": ("examples/suite/3-slab-2d/hBN/structure/hBN.cif", "2", True),
    "pa": ("examples/suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif", "3", False),
    "ec": ("examples/suite/5-molecule-0d/EC/OPT/EC_opt.cif", "4", False),
}
K_MESH_Q = r"k-point mesh \(SHRINK\): auto"
# one question, as QE's target pressure (qe.press defaults to 0): 0 = none, Enter = 0 or the parent's
EXTPRESS_Q = r"Target pressure \(GPa, 0 = none\) \[0\]"


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1",
               MPLBACKEND="Agg")
    return env


def _drive(tmp_path, args, rules, status=0):
    """mace_cli ARGS answered by RULES (the first match wins), Enter for any other question; it ends with exit status
    ``status`` (2: a piped answer was refused, Rule B of UXR2-Q1)."""
    spec = tmp_path / "rules.json"
    spec.write_text(json.dumps({"rules": rules, "known": [r"[\s\S]"]}))
    transcript = tmp_path / "transcript.json"
    run = subprocess.run([sys.executable, str(DRIVER), str(spec), str(transcript), str(MACE_CLI), *args],
                         cwd=tmp_path, env=_env(tmp_path), capture_output=True, text=True, timeout=300)
    record = json.loads(transcript.read_text()) if transcript.exists() else {}
    assert run.returncode == status and not record.get("error"), (record.get("error"), (run.stdout + run.stderr)[-3000:])
    return record.get("questions") or [], run.stdout + run.stderr


def _convert(tmp_path, name, rules=(), status=0):
    """The deck, the questions and the log; with ``status`` 2 (a refused piped answer) no deck is written: None."""
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    cif, dim, p1 = STRUCTURES[name]
    (tmp_path / "cif").mkdir(parents=True)
    shutil.copy(REPO_ROOT / cif, tmp_path / "cif")
    gate = [{"match": r"use these default settings\?", "answer": "n", "once": True},
            {"match": r"Select system dimensionality", "answer": dim}]
    if p1:
        gate += [{"match": r"use these default symmetry settings\?", "answer": "n"},
                 {"match": r"Select symmetry handling", "answer": "3"}]
    questions, log = _drive(tmp_path, ["convert", "--no-banner", "--cif_dir", "cif", "--output_dir", "out"],
                            gate + list(rules), status=status)
    decks = sorted((tmp_path / "out").glob("*.d12"))
    if status:
        assert not decks, log[-3000:]
        return None, questions, log
    assert len(decks) == 1, log[-3000:]
    return decks[0].read_text(), questions, log


def _asked(questions, pattern):
    import re
    return [q for q in questions if re.search(pattern, q.get("text", "") + q.get("prompt", ""), re.I | re.S)]


def _after(deck, keyword, n=1):
    lines = deck.splitlines()
    i = lines.index(keyword)
    return lines[i + 1:i + 1 + n]


# ---------------------------------------------------------------- (1) Enter-through = the base


@pytest.mark.parametrize("name", sorted(STRUCTURES))
def test_enter_through_custom_convert_writes_the_base_deck(tmp_path, name):
    deck, questions, _ = _convert(tmp_path, name)
    assert deck == (BASE / f"convert_{name}.d12").read_text()
    # the k-point mesh is asked of a periodic system only (manual p. 124, "if the system is periodic")
    assert bool(_asked(questions, K_MESH_Q)) == (name != "ec")
    # EXTPRESS is asked of a 3D cell only: CRYSTAL23 stops on it otherwise ("EXTPRESS ****
    # ONLY POSSIBLE IN 3 DIMENSIONS", crystal23/hbn_opt_extpress.excerpt.txt)
    assert bool(_asked(questions, EXTPRESS_Q)) == (name == "dia")


def test_enter_through_custom_opt2d12_writes_the_base_deck(tmp_path):
    stem = "1_dia_opt_BULK_OPTGEOM"
    src = TEST_DATA / "OPT" / f"{stem}.out"
    if not src.exists():
        pytest.skip("test/ corpus not present (gitignored)")
    for ext in (".out", ".d12"):
        shutil.copy(src.with_suffix(ext), tmp_path)
    questions, log = _drive(tmp_path, ["opt2d12", "--out-file", f"{stem}.out", "--d12-file", f"{stem}.d12"],
                            [{"match": r"use these exact settings for the new calculation", "answer": "n"}])
    new = [p for p in tmp_path.glob("*.d12") if p.name != f"{stem}.d12"]
    assert len(new) == 1, log[-3000:]
    assert new[0].read_text() == (BASE / "opt2d12_dia.d12").read_text()
    assert _asked(questions, EXTPRESS_Q)  # FULLOPTG parent: the pressure is offered, Enter = 0 = none


# ---------------------------------------------------------------- (2) SHRINK


@pytest.mark.parametrize("name,answer,shrink", [
    # SHRINK (manual p. 124): "IS ISP" on one line for a symmetrized deck
    ("dia", "8 16", ["8 16"]),
    # three equal factors on a cubic deck: IS1 = IS2 = IS3 = IS (p. 124), the one-line IS 8 with
    # MACE's ISP = 2 * IS = 16 (ISP "equal to 2*IS for conducting systems", p. 125)
    ("dia", "8 8 8", ["8 16"]),
    # a P1 slab: IS = 0, ISP = 2 * 8, then the factors along a, b and 1 along the vacuum (p. 124)
    ("hbn", "8 8 1", ["0 16", "8 8 1"]),
    # a polymer's second and third factors are 1
    ("pa", "8 1 1", ["0 16", "8 1 1"]),
])
def test_k_point_mesh_is_written_and_read_back(tmp_path, name, answer, shrink):
    deck, _, _ = _convert(tmp_path, name, [{"match": K_MESH_Q, "answer": answer}])
    assert _after(deck, "SHRINK", len(shrink)) == shrink
    base = (BASE / f"convert_{name}.d12").read_text().splitlines()
    assert [ln for ln in deck.splitlines() if ln not in shrink] == [ln for ln in base if ln not in
                                                                    _after("\n".join(base), "SHRINK", len(shrink))]
    # read back: the parser's k_points is the mesh as k_points_for_all_files takes it
    path = tmp_path / "back.d12"
    path.write_text(deck)
    parsed = CrystalInputParser(str(path)).parse()["k_points"]
    assert C.k_mesh_text(parsed) == C.k_mesh_text(shrink[-1])


def test_a_mesh_that_breaks_the_symmetry_is_refused_at_the_question(tmp_path):
    # diamond is cubic (Fd-3m, 227): its three directions are equivalent, and CRYSTAL stops on
    # different factors (SHRINK BREAKS SYMMETRY); the manual gives no rule to change them, so
    # MACE refuses the mesh with the reason (CRT-P1-decisions, CRY-KW1 stops). With one structure
    # the group is known at the question (S-B1 (a)): the mesh is refused there and asked again; piped, the refusal then
    # stops the run before it writes (UXR2-Q1 Rule B: exit status 2, nothing written), and the mesh it names is written
    _, questions, log = _convert(tmp_path / "refused", "dia", [{"match": K_MESH_Q, "answer": "8 8 4", "once": True}],
                                 status=2)
    assert len(_asked(questions, K_MESH_Q)) == 2, log[-3000:]
    assert ("Not this mesh: the k-point mesh 8 8 4 gives directions that space group 227 makes equivalent "
            "different factors, and CRYSTAL stops on such a mesh (SHRINK BREAKS SYMMETRY); set 8 8 8 instead") in log
    assert '"8 8 4" was refused at "k-point mesh (SHRINK)' in log, log[-3000:]
    deck, _, _ = _convert(tmp_path / "good", "dia", [{"match": K_MESH_Q, "answer": "8 8 8"}])
    assert _after(deck, "SHRINK") == ["8 16"]


def test_a_mesh_typed_for_several_structures_is_checked_per_deck(tmp_path):
    # several CIFs: the one answer may not fit every file's symmetry, so it is not checked at the question;
    # each deck is at write time: diamond's is refused with the reason, the P1 cell's written with the mesh
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    (tmp_path / "cif").mkdir()
    shutil.copy(REPO_ROOT / STRUCTURES["dia"][0], tmp_path / "cif")
    shutil.copy(REPO_ROOT / "tests/data/ux_cry/slab.cif", tmp_path / "cif" / "p1cell.cif")
    questions, log = _drive(tmp_path, ["convert", "--no-banner", "--cif_dir", "cif", "--output_dir", "out"],
                            [{"match": r"use these default settings\?", "answer": "n", "once": True},
                             {"match": r"Select system dimensionality", "answer": "1"},
                             {"match": K_MESH_Q, "answer": "8 8 4"}])
    assert len(_asked(questions, K_MESH_Q)) == 1
    decks = sorted(p.name for p in (tmp_path / "out").glob("*.d12"))
    assert len(decks) == 1 and decks[0].startswith("p1cell_"), log[-3000:]
    assert ("Not writing 1_dia_opt_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12: the k-point mesh "
            "8 8 4 gives directions that space group 227 makes equivalent") in log
    assert _after((tmp_path / "out" / decks[0]).read_text(), "SHRINK", 2) == ["0 16", "8 8 4"]


def test_bad_mesh_is_asked_again(tmp_path):
    # asked again at a terminal; piped, the refused answer stops the run (UXR2-Q1 Rule B: exit status 2, no deck)
    _, questions, log = _convert(tmp_path / "refused", "dia", [{"match": K_MESH_Q, "answer": "8 x", "once": True}], status=2)
    assert len(_asked(questions, K_MESH_Q)) == 2, log[-3000:]
    assert '"8 x" was refused at "k-point mesh (SHRINK)' in log, log[-3000:]
    deck, _, _ = _convert(tmp_path / "good", "dia", [{"match": K_MESH_Q, "answer": "4"}])
    assert _after(deck, "SHRINK") == ["4 8"]


def test_the_mesh_info_line_names_no_internal_key(tmp_path):
    # CRT-P1 "part a close-out" item 6: the convert info line drops "(k_points_for_all_files)"
    deck, _, log = _convert(tmp_path, "dia", [{"match": K_MESH_Q, "answer": "8 8 8"}])
    assert "k-points: 8 8 8" in log and "k_points_for_all_files" not in log
    assert _after(deck, "SHRINK") == ["8 16"]


# ---------------------------------------------------------------- (3) GUESSP

GUESSP_Q = r"Restart from parent density \(GUESSP\)\?"
# a committed OPT parent (diamond, B3LYP-D3) with its deck
PARENT = Path(__file__).parent / "data" / "existing_calcs"
F9 = b"a stand-in density matrix: GUESSP only needs a non-empty .f9 beside the .out\n"


def _opt2d12(tmp_path, rules=(), args=(), f9=True, parent_deck=None):
    for ext in (".out", ".d12"):
        shutil.copy(PARENT / f"dia_opt{ext}", tmp_path)
    if parent_deck is not None:
        (tmp_path / "dia_opt.d12").write_text(parent_deck)
    if f9:
        (tmp_path / "dia_opt.f9").write_bytes(F9)
    questions, log = _drive(tmp_path, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", *args],
                            list(rules))
    new = [p for p in tmp_path.glob("*.d12") if p.name != "dia_opt.d12"]
    assert len(new) == 1, log[-3000:]
    return new[0], questions, log


CUSTOM = [{"match": r"use these exact settings for the new calculation", "answer": "n"}]


def test_guessp_stages_the_parents_matrix(tmp_path):
    deck, questions, log = _opt2d12(tmp_path, CUSTOM + [{"match": GUESSP_Q, "answer": "y"}])
    lines = deck.read_text().splitlines()
    # p. 114: GUESSP in the SCF block; MACE's writer puts it before SCFDIR
    assert lines[lines.index("SCFDIR") - 1] == "GUESSP"
    assert deck.with_suffix(".f20").read_bytes() == F9
    # Enter: the deck the walk writes without a matrix, and no .f20
    (tmp_path / "enter").mkdir()
    plain, questions, _ = _opt2d12(tmp_path / "enter", CUSTOM)
    assert _asked(questions, GUESSP_Q)
    assert plain.read_text() == "\n".join(ln for ln in lines if ln != "GUESSP") + "\n"
    assert not plain.with_suffix(".f20").exists()


def test_guessp_is_not_asked_without_a_matrix(tmp_path):
    deck, questions, _ = _opt2d12(tmp_path, CUSTOM, f9=False)
    assert not _asked(questions, GUESSP_Q)
    assert "GUESSP" not in deck.read_text().splitlines()


@pytest.mark.parametrize("rules,args", [
    ([{"match": r"use these exact settings for the new calculation", "answer": "y"}], []),
    ([], ["--non-interactive"]),
])
def test_runs_that_ask_nothing_are_unchanged_by_a_matrix(tmp_path, rules, args):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with_f9, q1, _ = _opt2d12(tmp_path / "a", rules, args)
    without, q2, _ = _opt2d12(tmp_path / "b", rules, args, f9=False)
    assert not _asked(q1, GUESSP_Q)
    assert [q.get("prompt") for q in q1] == [q.get("prompt") for q in q2]
    assert with_f9.read_text() == without.read_text()
    assert not with_f9.with_suffix(".f20").exists()


def test_a_guessp_parent_keeps_todays_carry(tmp_path):
    parent = (PARENT / "dia_opt.d12").read_text().replace("SCFDIR\n", "GUESSP\nSCFDIR\n", 1)
    assert "GUESSP" in parent
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    deck, questions, _ = _opt2d12(tmp_path / "a", CUSTOM, parent_deck=parent)
    plain, _, _ = _opt2d12(tmp_path / "b", CUSTOM, parent_deck=parent, f9=False)
    assert not _asked(questions, GUESSP_Q)   # the parent deck already asks for it
    assert deck.read_text() == plain.read_text() and "GUESSP" in deck.read_text().splitlines()
    assert not deck.with_suffix(".f20").exists()


def test_guessp_is_refused_for_another_basis(tmp_path):
    from mace.codes.crystal.d12.CRYSTALOptToD12 import guessp_restart
    for ext in (".out", ".d12"):
        shutil.copy(PARENT / f"dia_opt{ext}", tmp_path)
    (tmp_path / "dia_opt.f9").write_bytes(F9)
    parent = (tmp_path / "dia_opt.d12").read_text()
    new = tmp_path / "child.d12"
    # one exponent of the parent's external carbon basis changed
    assert "13575.349682 " in parent
    new.write_text(parent.replace("13575.349682 ", "13000.0 ", 1))
    reason, staged = guessp_restart(str(tmp_path / "dia_opt.out"), str(tmp_path / "dia_opt.d12"), str(new))
    assert reason == "the basis set differs from the previous step" and staged is None
    assert "GUESSP" not in new.read_text().splitlines() and not new.with_suffix(".f20").exists()
    # the walk prints the reason and writes no GUESSP (guessp_chain.refusal, the engine's check)
    reason, staged = guessp_restart(str(tmp_path / "dia_opt.out"), str(tmp_path / "dia_opt.d12"),
                                    str(tmp_path / "dia_opt.d12"))
    assert reason is None and staged.read_bytes() == F9


# ---------------------------------------------------------------- (4) EXTPRESS


def _optgeom(opt_type, settings):
    f = io.StringIO()
    write_optimization_section(f, opt_type, {"type": opt_type, **settings})
    lines = f.getvalue().splitlines()
    return lines[lines.index("OPTGEOM"):lines.index("ENDOPT") + 1]


def test_extpress_is_written_in_hartree_per_bohr3():
    # p. 207: EXTPRESS inside OPTGEOM, "pres pressure in hartree/bohr3". Hand calculation:
    # 1 hartree/bohr³ = 4.3597447e-18 J / (5.29177211e-11 m)³ = 2.9421016e13 Pa = 29421.016 GPa,
    # so 1.0 GPa = 1 / 29421.016 = 3.39893e-05 hartree/bohr³, written to four decimals
    block = _optgeom("FULLOPTG", {"external_pressure": {"pressure": 1.0}})
    assert block[-3:] == ["EXTPRESS", "3.3989e-05", "ENDOPT"]
    # read back in GPa as written
    assert C.extpress_gpa("3.3989e-05") == 1.0
    assert C.extpress_gpa("1.0e-4") == 2.942   # 1e-4 * 29421.016 GPa, four digits


@pytest.mark.parametrize("opt_type", ["ATOMONLY", "CVOLOPT"])
def test_extpress_is_not_written_for_a_fixed_cell_or_volume(opt_type):
    assert "EXTPRESS" not in _optgeom(opt_type, {"external_pressure": {"pressure": 1.0}})
    assert "EXTPRESS" not in _optgeom("FULLOPTG", {"external_pressure": {"pressure": 1.0},
                                                   "cvolopt_type": "FULLOPTG"})


def test_extpress_round_trip_keeps_a_parents_record(tmp_path):
    deck = tmp_path / "p.d12"
    parent = ["t", "CRYSTAL", "0 0 0", "227", "3.567", "1", "6 0.125 0.125 0.125", "OPTGEOM", "FULLOPTG",
              "EXTPRESS", "0.0001", "ENDOPT", "BASISSET", "POB-TZVP-REV2", "END"]
    deck.write_text("\n".join(parent) + "\n")
    opt = CrystalInputParser(str(deck)).parse()["optimization_settings"]
    assert opt["external_pressure"] == {"pressure": 2.942, "written": "0.0001"}
    # unchanged: the parent's own text; a new pressure: its own value
    assert _optgeom("FULLOPTG", opt)[-3:-1] == ["EXTPRESS", "0.0001"]
    assert _optgeom("FULLOPTG", {**opt, "external_pressure": {"pressure": 2.0}})[-3:-1] == \
        ["EXTPRESS", "6.7979e-05"]   # 2 / 29421.016 = 6.79786e-05


def test_extpress_question_writes_the_pressure(tmp_path):
    deck, questions, _ = _convert(tmp_path, "dia", [{"match": EXTPRESS_Q, "answer": "1.0"}])
    block = deck.splitlines()
    block = block[block.index("OPTGEOM"):block.index("ENDOPT") + 1]
    assert block[-3:] == ["EXTPRESS", "3.3989e-05", "ENDOPT"]
    path = tmp_path / "back.d12"
    path.write_text(deck)
    assert CrystalInputParser(str(path)).parse()["optimization_settings"]["external_pressure"]["pressure"] == 1.0


def test_extpress_is_not_asked_for_atomonly(tmp_path):
    _, questions, _ = _convert(tmp_path, "dia", [{"match": r"Select optimization type", "choose": "ATOMONLY"}])
    assert not _asked(questions, EXTPRESS_Q)


def test_extpress_zero_writes_the_base_deck(tmp_path):
    # 0 = none (QE's press default): the deck the base wrote
    deck, questions, _ = _convert(tmp_path, "dia", [{"match": EXTPRESS_Q, "answer": "0"}])
    assert _asked(questions, EXTPRESS_Q)
    assert deck == (BASE / "convert_dia.d12").read_text()


@pytest.mark.parametrize("answer,expected", [
    ("", {"pressure": 2.942, "written": "0.0001"}),   # Enter keeps the parent's record
    ("0", None),                                      # 0 drops it, recorded over the parent's
    ("5", {"pressure": 5.0}),
])
def test_extpress_default_is_the_parents_pressure(monkeypatch, answer, expected):
    from mace.codes.crystal.d12.d12_calc_basic import _configure_optimization_impl
    parent = {"type": "FULLOPTG", "external_pressure": {"pressure": 2.942, "written": "0.0001"}}
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        return answer if "Target pressure" in prompt else ""
    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr("mace.codes.crystal.d12.menu_nav._REAL_INPUT", fake_input)
    opt = _configure_optimization_impl(current_settings=parent)
    assert [p for p in prompts if "Target pressure" in p] == ["\nTarget pressure (GPa, 0 = none) [2.942]: "]
    assert opt["external_pressure"] == expected


@pytest.mark.parametrize("dimensionality,asked", [
    (None, True), ("CRYSTAL", True), ("SLAB", False), ("POLYMER", False), ("MOLECULE", False)])
def test_extpress_is_asked_for_a_3d_cell_only(monkeypatch, dimensionality, asked):
    # opt2d12 passes the parent's dimensionality: a slab parent is not offered the pressure
    from mace.codes.crystal.d12.d12_calc_basic import _configure_optimization_impl
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        return ""
    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr("mace.codes.crystal.d12.menu_nav._REAL_INPUT", fake_input)
    opt = _configure_optimization_impl(current_settings={"type": "FULLOPTG"}, dimensionality=dimensionality)
    assert any("Target pressure" in p for p in prompts) == asked
    assert "external_pressure" not in opt


# ------------------------------------------------------------ the Setup rows (GUI Setup: the same CLI questions)
EXAMPLES = REPO_ROOT / "examples" / "gui"


def _setup(tmp_path, mode, calc, src, answers=None, f9=False):
    """One Setup run (mace/gui/setup.py run_setup, as POST /api/setup/run): its result and form rows by id."""
    from mace.gui import setup as S
    d = tmp_path / "src"
    for sub in ("structures", "outputs"):
        shutil.copytree(EXAMPLES / sub, d / sub)
    if f9:
        (d / "outputs" / "Si_sp.f9").write_text("placeholder\n")
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))                     # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)    # noqa: E731
    body = {"answers": answers or {}, "patches": {}, "preview": True, "json_text": None}
    r = S.run_setup(S.Request(body), mode, calc, tmp_path / "w", d / src, src, S.source_key(mode, d / src), get, put,
                    None, schema_info=S.schema())
    return r, {f["id"]: f for f in r["form"]}


def test_setup_rows_for_a_new_deck(tmp_path):
    pytest.importorskip("ase")
    r, form = _setup(tmp_path, "cif2d12", "OPT", "structures/MgO.cif")
    km, tp = form["k_mesh"], form["target_pressure"]
    assert (km["section"], km["kind"], km["default"], km["how"]) == ("k-points and SCF", "value", "auto", "cli")
    # the default line "Default 1 - From the structure · MACE" (the list's first choice); CRYSTAL's "required input"
    # is on the help line
    assert "CRYSTAL: SHRINK (required input)" in km["hint"] and km["source"] == "MACE"
    assert (tp["section"], tp["kind"], tp["default"], tp["unit"]) == ("Optimization", "value", "0", "GPa")
    assert tp["hint"] == "0 = none; written as hartree/bohr³ (EXTPRESS)" and tp["source"] == "CRYSTAL default"
    assert "guessp_restart" not in form and not km["changed"] and not tp["changed"]
    assert "EXTPRESS" not in r["deck"]


def test_setup_k_mesh_row_writes_the_mesh(tmp_path):
    pytest.importorskip("ase")
    r, form = _setup(tmp_path, "cif2d12", "OPT", "structures/MgO.cif", {"k_mesh": "8 8 8"})
    assert json.loads(r["json_text"])["k_points_for_all_files"] == "8 8 8" and form["k_mesh"]["changed"]
    assert _after(r["deck"], "SHRINK") == ["8 16"]


def test_setup_has_no_k_mesh_row_for_a_molecule(tmp_path):
    pytest.importorskip("ase")
    _, form = _setup(tmp_path, "cif2d12", "OPT", "structures/MgO.cif", {"dimensionality": "MOLECULE"})
    # no cell: no mesh; the pressure row grayed (mace convert still asks it for a molecule; CRYSTAL23 runs EXTPRESS
    # in 3D only)
    assert "k_mesh" not in form and form["target_pressure"]["disabled"] == "CRYSTAL23 runs EXTPRESS only for 3D structures"


def test_setup_has_no_target_pressure_row_for_a_slab(tmp_path):
    """CRYSTAL23 stops on EXTPRESS outside 3D: "ERROR **** EXTPRESS **** ONLY POSSIBLE IN 3 DIMENSIONS" (hBN slab,
    FULLOPTG, dev-amd20, 2026-11-10): the row is grayed with that reason and posts nothing. The slab keeps its
    k-point mesh row."""
    pytest.importorskip("ase")
    _, form = _setup(tmp_path, "cif2d12", "OPT", "structures/MgO.cif", {"dimensionality": "SLAB"})
    assert form["target_pressure"]["disabled"] == "CRYSTAL23 runs EXTPRESS only for 3D structures" and "k_mesh" in form


def test_setup_target_pressure_row_writes_extpress(tmp_path):
    pytest.importorskip("ase")
    r, form = _setup(tmp_path, "cif2d12", "OPT", "structures/MgO.cif", {"target_pressure": "5"})
    opt = json.loads(r["json_text"])["optimization_settings"]
    assert opt["external_pressure"] == {"pressure": 5.0} and form["target_pressure"]["value"] == "5.0"
    # 5 GPa / 29421.016 GPa per hartree/bohr³ = 1.69947e-4 (the deck's four digits)
    assert _after(r["deck"], "EXTPRESS") == ["1.6995e-04"]


def test_setup_has_no_target_pressure_row_for_a_fixed_cell(tmp_path):
    pytest.importorskip("ase")
    _, form = _setup(tmp_path, "cif2d12", "OPT", "structures/MgO.cif", {"opt_type": "ATOMONLY"})
    assert "target_pressure" not in form


def test_setup_guessp_row_needs_the_parents_matrix(tmp_path):
    _, form = _setup(tmp_path / "a", "opt2d12", "SP", "outputs/Si_sp.out")
    assert "guessp_restart" not in form
    r, form = _setup(tmp_path / "b", "opt2d12", "SP", "outputs/Si_sp.out", f9=True)
    g = form["guessp_restart"]
    assert (g["section"], g["kind"], g["default"], g["value"]) == ("k-points and SCF", "yesno", "No", "No")
    assert "CRYSTAL: GUESSP" in g["hint"] and "GUESSP" not in r["deck"].split()


def test_setup_guessp_row_writes_the_key_and_the_deck(tmp_path):
    r, form = _setup(tmp_path, "opt2d12", "SP", "outputs/Si_sp.out", {"guessp_restart": True}, f9=True)
    assert json.loads(r["json_text"])["guessp_restart"] is True and form["guessp_restart"]["changed"]
    # the printed command (--options-file) reads the key as the question does: GUESSP in the deck
    assert "GUESSP" in r["deck"].split(), r["log"][-1500:]


def test_one_label_on_every_surface():
    """CRT-P1 "part a close-out" items 1 and 4: the CLI asks what the GUI row is called
    ("Target pressure", QE's label, qe/schema.py; "Restart from parent density (GUESSP)", short
    enough not to wrap), and each row's pattern is the CLI's question."""
    import re
    import inspect
    from mace.gui import setup as S
    from mace.codes.crystal.d12 import d12_calc_basic, d12_interactive
    tp, gp = S.FIELD["target_pressure"], S.FIELD["guessp_restart"]
    assert tp.label == "Target pressure" and gp.label == "Restart from parent density (GUESSP)"
    assert re.search(tp.match, "\nTarget pressure (GPa, 0 = none) [0]: ")
    assert re.search(gp.match, "\nRestart from parent density (GUESSP)? [y/N] ")
    assert "External pressure" not in inspect.getsource(d12_calc_basic._configure_optimization_impl)
    assert "Restart from parent density (GUESSP)?" in inspect.getsource(d12_interactive)


def test_the_stand_ins_are_gone():
    """The three questions are the rows' own now: no _D12_COMMON stand-in answers them with Enter."""
    from mace.gui import setup as S
    text = "\n".join(S._D12_COMMON)
    assert "SHRINK" not in text and "Target pressure" not in text and "GUESSP" not in text
    known = {m: S.known_questions(m) for m in ("cif2d12", "opt2d12")}
    assert S.FIELD["k_mesh"].match in known["cif2d12"] and S.FIELD["guessp_restart"].match in known["opt2d12"]
    assert all(S.FIELD["target_pressure"].match in k for k in known.values())


# ------------------------------------------------------------ the decks CRYSTAL23 ran (tests/data/cry_kw1/crystal23)
RAN = Path(__file__).parent / "data" / "cry_kw1" / "crystal23"
PBE = [{"match": "Select method type", "choose": "Density Functional Theory (DFT)"},
       {"match": "Select functional category", "choose": "GGA Functionals"},
       {"match": r"Select [\w/ -]*functional \(default", "choose": "PBE"}]


@pytest.mark.parametrize("deck, rules", [
    ("dia_sp_shrink", [{"match": r"Select calculation type", "choose": "SP"}, {"match": K_MESH_Q, "answer": "6 12"}]),
    ("dia_pbe_opt_extpress", PBE + [{"match": K_MESH_Q, "answer": "6 12"}, {"match": EXTPRESS_Q, "answer": "1.0"}]),
])
def test_the_route_writes_the_deck_crystal23_ran(tmp_path, deck, rules):
    """CRYSTAL23 took these decks on dev-amd20 (README.md beside them): SHRINK 6 12 read as "SHRINK. FACT.(MONKH.)
    6 6 6 ... SHRINKING FACTOR(GILAT NET) 12", EXTPRESS as "NOW EXTERNAL STRESS TAKEN INTO ACCOUNT" and an ENTHALPY."""
    text, _, _ = _convert(tmp_path, "dia", rules)
    assert text == (RAN / f"{deck}.d12").read_text()
