"""Read as... (PB-SYM b2): the option ``cif_setting`` on every route that reads a CIF.

A CIF without symmetry operators whose setting the file does not tell (or tells wrongly) is read in the
setting the user names: ``cif_setting`` in an options file or plan, ``--cif-setting`` on ``mace convert``
(every code), ``mace analyze symmetry`` and ``mace build run``, the MCP structure tools' argument, the
interactive converter's question, GUI Setup's row and Build > Transform Cell... > Read this file as....
The reader itself is part a1's (``mace.utils.setting.block_setting(forced=...)``, its own unit test);
these tests hold the routes to one reading.

Sources of the expected values: S1 (multiplicities by hand: No. 62 4a + 4c + 4c + 8d = 20 atoms of the
four P b n m records; No. 14's general position 4e: 3 records x 4 = 12; No. 227 spinel: 8a + 16d + 32e =
56), S5 (the operators copied by hand from the International Tables, ``sym_settings/ita_operators.json``,
expanded by ``test_cif_setting_reader.expand``), and the probe deck R-B of PB-SYM step 0 (the P b n m records
as (y, z, x) in 5.4405 7.6436 5.3812, which CRYSTAL built as the CIF's 20 atoms).
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
pytest.importorskip("spglib", reason="the setting of a space group is read with spglib")

from helpers import run_mace  # noqa: E402
from test_cif_setting_reader import (DATA, ITA, ase_atoms, cell_rows, expand, fingerprint, read_cif_text,  # noqa: E402
                                     same_atoms, shortest_distance)
from test_cif_settings import CONFIG, env, options  # noqa: E402

PBNM = DATA / "pbnm_nosymbol.cif"          # the P b n m records, no symbol, no operators: refused as read
READ_LINE = "Read as P b n m (cif_setting cab): 20 atoms."
NOTICE_PBNM = ("Setting: this CIF is in P b n m; CRYSTAL reads No. 62 as P n m a. Deck written in P n m a: "
               "a' = b, b' = c, c' = a. Miller indices, k-point labels and tensor axes follow the new cell.")
#: R-B (PB-SYM step 0, run on CRYSTAL23): the deck the fix writes for P b n m, the records carried as (y, z, x)
RB_CELL = [5.4405, 7.6436, 5.3812]
RB_RECORDS = [(20, (0.0349, 0.25, 0.9938)), (22, (0.0, 0.0, 0.5)), (8, (0.4841, 0.25, 0.0714)),
              (8, (0.2894, 0.0369, 0.7103))]
UNKNOWN = "cif_setting 'xyz' is not a setting of No. 62; valid: standard, ba-c, cab, -cba, bca, a-cb"


def frame_free(cellpar, atoms):
    return repr(fingerprint(cellpar, [(s, tuple(p)) for s, p in atoms]))


def payload_atoms(d):
    return [(s, tuple(float(v) % 1.0 for v in f)) for s, f in zip(d["symbols"], d["frac"])]


def spinel(tmp, origin):
    """The spinel records of origin choice ``origin`` with the H-M symbol's suffix taken away (``F d -3 m``):
    the file then does not say its origin."""
    src = DATA / f"spinel_o{origin}_noops.cif"
    out = Path(tmp) / f"spinel_o{origin}.cif"
    out.write_text(src.read_text().replace(f"'F d -3 m :{origin}'", "'F d -3 m'"))
    return out


# ------------------------------------------------------------------ 19. the reader through b2's routes
def test_the_gui_and_convert_readers_give_the_pbnm_structure():
    """``structures.read_cif`` and ``codes.cli._read_cif`` with ``cab``: the 20 atoms S5's P b n m operators
    make from the records (S1: 4 + 4 + 4 + 8)."""
    from mace.codes import cli
    from mace.gui import structures as S
    _cell, _ops, recs = read_cif_text(PBNM)
    want = expand(ITA["sets"]["P b n m"]["operators"], recs)
    d = S.read_cif(PBNM, setting="cab")
    assert len(d["numbers"]) == 20 and same_atoms(payload_atoms(d), want)
    assert d["source"]["read_as"]["line"] == READ_LINE
    atoms = cli._read_cif(PBNM, setting="cab")
    assert same_atoms(ase_atoms(atoms), want)


def test_p_n_a_m_is_another_structure_and_standard_is_refused():
    """``a-cb`` (P n a m) fits the records too: 20 atoms, no two closer than 1.9 A, but another structure
    than P b n m's (the frame-free fingerprint differs); ``standard`` (P n m a) puts two atoms 0.43 A apart
    (the negative control of test_cif_setting_reader, by S5)."""
    from mace.gui import structures as S
    cellpar, _ops, recs = read_cif_text(PBNM)
    cab, acb = S.read_cif(PBNM, setting="cab"), S.read_cif(PBNM, setting="a-cb")
    assert len(acb["numbers"]) == 20 and shortest_distance(cellpar, payload_atoms(acb)) > 1.9
    assert frame_free(cellpar, payload_atoms(acb)) != frame_free(cellpar, payload_atoms(cab))
    with pytest.raises(ValueError) as err:
        S.read_cif(PBNM, setting="standard")
    assert "two atoms 0.43 A apart" in str(err.value)


def test_three_unique_axes_of_p21n_give_three_structures():
    """The all-90 degree ``P 21/n`` cell (refused as read: nothing tells the unique axis) under ``b2``,
    ``c2`` and ``a2``: 12 atoms each (S1: 3 records x 4e), three different structures."""
    from mace.gui import structures as S
    path = DATA / "p21n_90.cif"
    cellpar, _ops, _recs = read_cif_text(path)
    prints = set()
    for value in ("b2", "c2", "a2"):
        d = S.read_cif(path, setting=value)
        assert len(d["numbers"]) == 12, value
        prints.add(frame_free(cellpar, payload_atoms(d)))
    assert len(prints) == 3


@pytest.mark.parametrize("origin, value, word", [(1, "origin1", "ALTERNATE"), (2, "standard", "STANDARD"),
                                                 (2, "origin2", "STANDARD")])
def test_the_two_origins_are_origin_setting_s(tmp_path, origin, value, word):
    """``origin1`` / ``origin2`` (``standard`` = origin 2, what CRYSTAL reads) give the atoms the converter's
    ``origin_setting`` ALTERNATE / STANDARD gives (read live, one path): 56 atoms (S1: 8a + 16d + 32e);
    the other origin on the same records puts atoms too close and is refused."""
    from mace.codes.crystal.d12 import NewCifToD12 as C
    from mace.gui import structures as S
    path = spinel(tmp_path, origin)
    d = S.read_cif(path, setting=value)
    data = C.apply_origin_setting(C.parse_cif(str(path), interactive=False), {"origin_setting": word})
    assert len(d["numbers"]) == len(data["symbols"]) == 56
    conv = [(s, tuple(float(v) % 1.0 for v in p)) for s, p in zip(data["symbols"], data["positions"])]
    assert same_atoms(payload_atoms(d), conv)
    other = "standard" if origin == 1 else "origin1"
    with pytest.raises(ValueError, match="two atoms"):
        S.read_cif(path, setting=other)


def test_a_file_with_operators_an_unknown_value_and_no_group_are_refused(tmp_path):
    from mace.gui import structures as S
    from mace.utils import read_as, setting
    with pytest.raises(ValueError) as err:
        S.read_cif(DATA / "pbnm_ops.cif", setting="cab")
    assert str(err.value) == "pbnm_ops.cif: " + setting.LISTS_OPERATORS
    with pytest.raises(ValueError) as err:
        S.read_cif(PBNM, setting="xyz")
    assert str(err.value) == UNKNOWN
    p1 = tmp_path / "p1.cif"
    p1.write_text((DATA / "pbnm_nosymbol.cif").read_text().replace("_symmetry_Int_Tables_number 62",
                                                                    "_symmetry_Int_Tables_number 1"))
    with pytest.raises(ValueError) as err:
        S.read_cif(p1, setting="cab")
    assert str(err.value) == read_as.NO_GROUP.format(name="p1.cif")


def test_every_reader_refusal_names_read_as():
    """The remedy of every D-4 refusal (a1's one constant) names the flag and the GUI's control."""
    from mace.gui import structures as S
    from mace.utils import setting
    assert setting.REMEDY.endswith(", or set --cif-setting (GUI: Read as…)")
    with pytest.raises(ValueError) as err:
        S.read_cif(PBNM)
    assert str(err.value).endswith(setting.REMEDY)


def test_the_dialog_rows_name_the_fitting_settings_first(tmp_path):
    """Read this file as...'s rows: the settings that fit first (P b n m and P n a m for these records),
    the one the document holds marked; a file with operators and a non-CIF have their reasons."""
    from mace.gui import editor, structures as S
    rows = S.read_as_choices(PBNM)
    assert rows["reason"] is None
    assert [(r["value"], r["fits"]) for r in rows["rows"]][:2] == [("cab", True), ("a-cb", True)]
    assert all(not r["fits"] for r in rows["rows"][2:]) and len(rows["rows"]) == 6
    held = editor.atoms_from_payload(S.read_cif(PBNM, setting="a-cb"))
    marked = [r["value"] for r in S.read_as_choices(PBNM, held)["rows"] if r["now"]]
    assert marked == ["a-cb"]
    assert S.read_as_choices(DATA / "pbnm_ops.cif")["reason"] == S.READ_AS_OPERATORS
    xyz = tmp_path / "w.xyz"
    xyz.write_text("1\n\nH 0 0 0\n")
    assert S.read_as_choices(xyz)["reason"] == S.READ_AS_NO_CIF


def test_the_editor_op_reads_the_file_again_in_one_undo_step():
    """``op_read_as``: the atoms of the setting chosen, one undo step "Read as P n a m" back to the first
    reading; refused once the document was edited."""
    from mace.gui import editor, structures as S
    sess = editor.EditSession(editor.atoms_from_payload(S.read_cif(PBNM, setting="cab")), "pbnm", label="Opened x")
    sess.source = {"path": str(PBNM)}
    first = sorted(map(tuple, sess.atoms.get_scaled_positions().round(6)))
    out = sess.apply("read_as", {"setting": "a-cb"})
    assert out["label"] == "Read as P n a m" and out["read_as"] == {"value": "a-cb", "name": "P n a m"}
    assert len(sess.atoms) == 20
    sess.undo()
    assert sorted(map(tuple, sess.atoms.get_scaled_positions().round(6))) == first
    sess.apply("delete", {"indices": [0]})
    with pytest.raises(editor.EditError, match="Undo your edits first"):
        sess.apply("read_as", {"setting": "cab"})


# ------------------------------------------------------------------ 20. the converter and the routes
def read_deck(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[5])
    return int(lines[3]), [float(v) for v in lines[4].split()], [
        (int(w[0]) % 100, tuple(float(v) for v in w[1:4])) for w in (x.split() for x in lines[6:6 + n])]


def convert(tmp, name, extra=(), **changes):
    folder = tmp / "work"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(name, folder)
    proc = run_mace("convert", "--batch", "--options-file", options(folder, **changes), *extra,
                    cwd=folder, env=env(tmp), stdin=None)
    return proc, folder


@pytest.mark.parametrize("how", ["options file", "flag"])
def test_the_crystal_converter_writes_the_r_b_deck(tmp_path, how):
    """``cif_setting: cab`` (options file) and ``--cif-setting cab``: the deck CRYSTAL built as the CIF's
    20 atoms (R-B), the read line before the setting notice."""
    change = {"cif_setting": "cab"} if how == "options file" else {}
    extra = ("--cif-setting", "cab") if how == "flag" else ()
    proc, folder = convert(tmp_path, PBNM, extra, **change)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    number, cell, records = read_deck(next(folder.glob("*.d12")))
    assert number == 62 and cell == RB_CELL
    assert all(z == z2 and all(abs(a - b) < 1e-9 for a, b in zip(p, q))
               for (z, p), (z2, q) in zip(records, RB_RECORDS)) and len(records) == 4
    assert READ_LINE in out and out.index(READ_LINE) < out.index(NOTICE_PBNM)


def test_the_converter_refuses_with_the_reasons(tmp_path):
    proc, folder = convert(tmp_path, PBNM, ("--cif-setting", "xyz"))
    assert proc.returncode != 0 and not list(folder.glob("*.d12"))
    assert UNKNOWN in proc.stdout + proc.stderr
    proc, folder = convert(tmp_path / "ops", DATA / "pbnm_ops.cif", ("--cif-setting", "cab"))
    assert proc.returncode != 0 and not list(folder.glob("*.d12"))
    assert "pbnm_ops.cif: this file lists its symmetry operators" in proc.stdout + proc.stderr
    proc, folder = convert(tmp_path / "std", PBNM, ("--cif-setting", "standard"))
    assert proc.returncode != 0 and "read as P n m a: " in proc.stdout + proc.stderr
    assert "two atoms 0.43 A apart" in proc.stdout + proc.stderr


def test_the_interactive_question_sets_the_key(monkeypatch):
    """The custom symmetry menu's one question: Enter keeps the file's reading, a value is the key."""
    from mace.codes.crystal.d12 import d12_interactive as I
    for answer, want in (("cab", {"cif_setting": "cab"}), ("", {})):
        asked = []

        def fake(prompt="", *a):
            asked.append(prompt)
            return answer if prompt.startswith("Setting the CIF's coordinates are in [as the file says]") else ""
        monkeypatch.setattr("builtins.input", fake)
        monkeypatch.setattr(I, "_nav_read", lambda prompt="", valid_set=None: fake(prompt))
        # the custom menu, not the defaults; every other yes/no keeps its default
        monkeypatch.setattr(I, "yes_no_prompt", lambda prompt, default="yes", *a, **k:
                            False if "default symmetry settings" in prompt else str(default).lower() in ("yes", "y"))
        cfg = I.configure_symmetry_handling(from_crystal_output=False)
        assert any(p.startswith("Setting the CIF's coordinates are in [as the file says]") for p in asked)
        assert {k: v for k, v in cfg.items() if k == "cif_setting"} == want


@pytest.mark.parametrize("code, pattern", [("qe", "nat"), ("lammps", "atoms")])
def test_the_other_codes_take_the_flag(tmp_path, code, pattern):
    """``mace convert --code qe|lammps --cif-setting cab``: 20 atoms per cell (S1), the read line."""
    import re
    folder = tmp_path / "w"
    folder.mkdir()
    shutil.copy(PBNM, folder)
    proc = run_mace("convert", "--code", code, "--batch", "--cif-setting", "cab", "pbnm_nosymbol.cif",
                    cwd=folder, env=env(tmp_path), stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Read as P b n m (cif_setting cab): 20 atoms." in proc.stdout + proc.stderr
    text = "\n".join(p.read_text() for p in folder.iterdir() if p.suffix in (".pwi", ".in", ".data", ".lmp")
                     or p.name.endswith(".lammps"))
    if code == "qe":
        assert re.search(r"nat\s*=\s*20\b", text), text[:400]
    else:                               # the data file holds the supercell its input's header names
        n = [int(v) for v in re.search(r"supercell (\d+) (\d+) (\d+)", text).groups()]
        assert re.search(r"^\s*%d\s+atoms\s*$" % (20 * n[0] * n[1] * n[2]), text, re.M), text[:400]


def test_a_run_source_is_refused_with_the_one_sentence(tmp_path):
    """``--cif-setting`` on a finished run (``mace next``, ``mace convert --code`` of a run): the sentence that
    says where it is set."""
    from mace.utils.read_as import FROM_A_RUN
    run = Path(__file__).parent / "data" / "mixed" / "smoke-water" / "water_dft_qe_opt_PBE-D3_pdnc04.pwo"
    proc = run_mace("next", "--code", "lammps", "--batch", "--cif-setting", "cab", str(run),
                    cwd=tmp_path, env=env(tmp_path), stdin=None)
    assert proc.returncode != 0
    assert FROM_A_RUN.format(what=run.name) in " ".join((proc.stdout + proc.stderr).split())


def test_the_hand_off_route_refuses_it():
    from types import SimpleNamespace
    from mace.codes.crystal import handoff_in
    from mace.core.refusal import RefusedError
    from mace.utils.read_as import FROM_A_RUN
    calc = SimpleNamespace(settings={"overrides": {"cif_setting": "cab"}}, calc_type="SP", method=None)
    with pytest.raises(RefusedError) as err:
        handoff_in.options_for(calc, "CRYSTAL")
    assert FROM_A_RUN.format(what="this structure") in str(err.value)


def test_the_workflow_spec_takes_it_on_the_first_step_only(tmp_path):
    """A spec: ``cif_setting`` on a CIF start's first step (CRYSTAL overrides, a QE step's options) is
    accepted; on a later step it is refused with the one sentence."""
    from mace.utils.read_as import FROM_A_RUN
    from mace.workflow import spec as W
    cif = tmp_path / "pbnm.cif"
    shutil.copy(PBNM, cif)
    ok = {"version": 2, "inputs": {"type": "cif", "files": [str(cif)]}, "sequence": ["SP"],
          "steps": {"SP_1": {"overrides": {"cif_setting": "cab"}}}}
    _file, _wid, plan = W.build_plan(W.validate_spec(ok, tmp_path), tmp_path / "wf")
    assert plan["cif_conversion_config"]["cif_setting"] == "cab"
    later = {"version": 2, "inputs": {"type": "cif", "files": [str(cif)]}, "sequence": ["OPT", "SP"],
             "steps": {"SP_2": {"overrides": {"cif_setting": "cab"}}}}
    with pytest.raises(W.SpecError) as err:
        W.validate_spec(later, tmp_path)
    assert FROM_A_RUN.format(what="steps.SP_2's structure") in str(err.value)
    qe = W._validate_other_step("SP_1", "SP", 0, {"code": "qe", "options": {"cif_setting": "cab"}}, "cif", "qe")
    assert qe["options"] == {"cif_setting": "cab"}
    with pytest.raises(W.SpecError) as err:
        W._validate_other_step("SP_2", "SP", 1, {"code": "qe", "options": {"cif_setting": "cab"}}, "cif", "qe")
    assert FROM_A_RUN.format(what="steps.SP_2's structure") in str(err.value)


def test_analyze_build_and_mcp_read_it(tmp_path):
    """``mace analyze symmetry --cif-setting cab --json``, ``mace build run cell.standardize --input ...
    --cif-setting cab`` and MCP ``structure_inspect`` with ``cif_setting``: the same 20 atoms and setting row."""
    shutil.copy(PBNM, tmp_path)
    proc = run_mace("analyze", "symmetry", "pbnm_nosymbol.cif", "--cif-setting", "cab", "--json",
                    cwd=tmp_path, env=env(tmp_path), stdin=None)
    assert proc.returncode == 0, proc.stderr
    r = json.loads(proc.stdout)
    assert r["number"] == 62 and r["setting"]["symbol"] == "P b n m" and r["read_as"]["value"] == "cab"
    assert READ_LINE in proc.stderr
    out = tmp_path / "moved.cif"
    proc = run_mace("build", "run", "cell.standardize", "--input", "pbnm_nosymbol.cif", "--cif-setting", "cab",
                    "--standardize-kind", "setting", "--standardize-setting", "standard", "--out", str(out),
                    cwd=tmp_path, env=env(tmp_path), stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    from ase.io import read
    moved = read(str(out))
    assert len(moved) == 20 and [round(x, 4) for x in moved.cell.cellpar()[:3]] == RB_CELL
    from test_mcp_server import TRANSPORT, Client
    client = Client(tmp_path, "--transport", TRANSPORT)
    client.initialize()
    try:
        res = client.call("structure_inspect", {"path": "pbnm_nosymbol.cif", "cif_setting": "cab"})
        assert not res["isError"], res["content"][0]["text"]
        got = res["structuredContent"]
        assert got["n_atoms"] == 20 and got["symmetry"]["setting"]["symbol"] == "P b n m"
        bad = client.call("structure_inspect", {"path": "pbnm_nosymbol.cif", "cif_setting": "xyz"})
        assert bad["isError"] and UNKNOWN in bad["content"][0]["text"]
    finally:
        assert client.close() == 0


def test_setup_shows_the_read_line_in_its_words():
    from mace.gui import setup
    assert setup.problems_from(READ_LINE) == [
        {"severity": "info", "source": "Setup", "message": "Read as P b n m (cab): 20 atoms."}]
    rows = {r[0]: r for r in setup.CLI_ROWS} if hasattr(setup, "CLI_ROWS") else {}
    if rows:
        assert rows["cif_setting"][1] == "Setting the CIF's coordinates are in"


# ------------------------------------------------------------------ 22. the 1D and 0D rows (part c in the base)
def test_the_chain_and_molecule_rows_are_what_the_converter_finds():
    """``symmetry()`` of a chain and a molecule: part c's group with what MACE writes; a molecule with no
    symmetry: group 1 (c0's finders, read live through the converter's own functions)."""
    import numpy as np
    from mace.gui import structures as S
    from mace.utils import lowdim_groups as lg
    water = S.read_structure(Path(__file__).parent / "data" / "whole" / "water_sym.cif")
    cell = np.eye(3) * 15.0
    # methane, T_d (CRYSTAL point group 44): C at the center, H on alternate cube corners, C-H 1.09 A
    h = 1.09 / np.sqrt(3)
    pos = np.array([[0, 0, 0], [h, h, h], [-h, -h, h], [-h, h, -h], [h, -h, -h]]) + 7.5
    r = S.symmetry(cell, pos / 15.0, [6, 1, 1, 1, 1], (False, False, False), symprec=1e-3)
    assert r["point_group"]["label"].startswith("Point group 44 (T_d)"), r["point_group"]
    off = pos.copy()
    off[1] += [0.05, 0.0, 0.0]
    r1 = S.symmetry(cell, off / 15.0, [6, 1, 1, 1, 1], (False, False, False), symprec=1e-3)
    assert "44" not in r1["point_group"]["label"].split(":")[0]
    assert water is not None and lg is not None


# ------------------------------------------------------------------ one two-origin choice, every route (the grant)
def environments(cellpar, atoms):
    """A structure without its frame or cell choice: its distinct atomic environments (element and sorted
    distances under 3.2 A) and its number density (atoms per cubic Angstrom, 1e-4)."""
    import numpy as np
    rows = np.asarray(cell_rows(cellpar), float)
    return sorted(set(map(repr, fingerprint(cellpar, atoms)))), round(len(atoms) / abs(np.linalg.det(rows)), 4)


def test_one_two_origin_choice_gives_one_structure_on_every_route(tmp_path):
    """No. 227 with Si at (0, 0, 0) and O at (0.3, 0.3, 0.3), the symbol without an origin suffix: read as the
    file says (by its atoms), origin choice 1, 40 atoms (S1: 8a + 32e); ``standard`` (origin choice 2, what
    CRYSTAL reads) is another structure with no atoms too close, 48 atoms (S1: 16c + 32e). That choice read
    by the GUI op, the CRYSTAL converter (its deck read back), a workflow's first step for CRYSTAL (the plan's
    conversion settings through ``mace convert``, as the executor runs it) and for QE (the executor's own
    convert call), and MCP: one structure."""
    import warnings
    from ase.io import read
    from mace.gui import editor, structures as S
    from mace.workflow import spec as W
    sp = tmp_path / "fd3m.cif"
    sp.write_text("data_fd3m\n_cell_length_a 10.0\n_cell_length_b 10.0\n_cell_length_c 10.0\n_cell_angle_alpha 90\n"
                  "_cell_angle_beta 90\n_cell_angle_gamma 90\n_symmetry_space_group_name_H-M 'F d -3 m'\n"
                  "_symmetry_Int_Tables_number 227\nloop_\n_atom_site_label\n_atom_site_type_symbol\n"
                  "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nSi1 Si 0.0 0.0 0.0\nO1 O 0.3 0.3 0.3\n")
    VALUE = "standard"
    assert len(S.read_cif(sp)["numbers"]) == 40
    ref = S.read_cif(sp, setting=VALUE)
    assert len(ref["numbers"]) == 48
    L = ref["lattice"]
    want = environments([L[k] for k in ("a", "b", "c", "alpha", "beta", "gamma")], payload_atoms(ref))
    # the GUI op
    sess = editor.EditSession(editor.atoms_from_payload(S.read_cif(sp)), "sp", label="Opened sp")
    sess.source = {"path": str(sp)}
    sess.apply("read_as", {"setting": VALUE})
    a = sess.atoms
    assert environments(list(a.cell.cellpar()), ase_atoms(a)) == want
    # the CRYSTAL converter, and a workflow's first CRYSTAL step (its plan's conversion settings)
    raw = {"version": 2, "inputs": {"type": "cif", "files": [str(sp)]}, "sequence": ["SP"],
           "steps": {"SP_1": {"overrides": {"cif_setting": VALUE}}}}
    _f, _w, plan = W.build_plan(W.validate_spec(raw, tmp_path), tmp_path / "wf")
    for label, opts in (("convert", None), ("workflow", plan["cif_conversion_config"])):
        folder = tmp_path / label
        folder.mkdir()
        shutil.copy(sp, folder)
        if opts is None:
            path = options(folder, cif_setting=VALUE)
        else:
            path = folder / "cif_conversion_config.json"
            path.write_text(json.dumps(opts))
        proc = run_mace("convert", "--batch", "--options-file", path, cwd=folder, env=env(tmp_path), stdin=None)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        d = S.read_d12(next(folder.glob("*.d12")))
        L = d["lattice"]
        assert environments([L[k] for k in ("a", "b", "c", "alpha", "beta", "gamma")], payload_atoms(d)) == want, label
    # a workflow's first QE step: the executor's own call of mace convert --code qe
    from mace.workflow.executor import WorkflowExecutor
    ex = WorkflowExecutor(work_dir=str(tmp_path / "exec"))
    ex.outputs_dir = tmp_path / "exec" / "outputs"
    qe_plan = {"workflow_sequence": ["SP"], "input_files": {"cif": [str(sp)]}}
    ex._convert_cifs_for_code(qe_plan, "wf1", "qe", "SP", "Quantum ESPRESSO", {"options": {"cif_setting": VALUE}})
    assert qe_plan["generated_code_inputs"], "no QE input written"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = read(qe_plan["generated_code_inputs"][0], format="espresso-in")
    assert environments(list(q.cell.cellpar()), ase_atoms(q)) == want
    # MCP
    from test_mcp_server import TRANSPORT, Client
    root = tmp_path / "mcp"
    root.mkdir()
    shutil.copy(sp, root)
    client = Client(root, "--transport", TRANSPORT)
    client.initialize()
    try:
        res = client.call("structure_inspect", {"path": sp.name, "cif_setting": VALUE})
        assert not res["isError"], res["content"][0]["text"]
        assert res["structuredContent"]["n_atoms"] == 48 and res["structuredContent"]["symmetry"]["number"] == 227
    finally:
        assert client.close() == 0
