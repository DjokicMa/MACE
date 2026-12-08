"""MAG-b row 6: the shared command-line block, ``mace.magnetic.cli`` (MAG-SPEC §6.1, §6.2, §11.2).

The table of one structure equals ``tests/data/mag_golden/list_NiO.txt`` at 80 columns and ``list_NiO_120.txt`` at
120 (SPEC §6.1's sample with the counts per magnetic cell, as MAG-a counts them); the question, driven by scripted
answers, reproduces ``ask_crystal.txt`` and ``ask_qe.txt`` line for line (SPEC §6.2's transcripts); ``expand`` with
a fake writer makes the tree and records its inputs; the flags come from ``specs.FIELDS``; ``request_from`` and
``conflicts``; and the folder rule over the six files of SPEC §11.2's sample: ``folder_lines`` equals
``folder_summary.txt``, the SPEC's sample character for character (12 inputs for 6 structures), the "this cell"
and no-pick variants, ids refused for a folder, and diamond written exactly as a run without the rule writes it.
"""
import argparse
import json
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from mace.magnetic import cli, specs, study, texts
from test_mag_b_study import NIO_CIF, nio_file, p1_cif, read

GOLD = REPO_ROOT / "tests" / "data" / "mag_golden"


def _gold(name):
    return (GOLD / name).read_text(encoding="utf-8").rstrip("\n").split("\n")


@pytest.fixture(scope="module")
def nio(tmp_path_factory):
    path = nio_file(tmp_path_factory.mktemp("nio"))
    return path, read(path)


def test_the_table_at_80_and_120_columns(nio):
    path, structure = nio
    st = study.plan(structure, study.Request(order="antiferromagnetic", cell="2x"), code="crystal", source=path)
    assert cli.table_lines(st) == _gold("list_NiO.txt")
    assert cli.table_lines(st, width=120) == _gold("list_NiO_120.txt")
    assert all(len(line) <= 79 for line in cli.table_lines(st))


def test_this_cell_names_the_larger_cells(nio):
    path, structure = nio
    st = study.plan(structure, study.Request(order="antiferromagnetic"), code="crystal", source=path)
    lines = cli.table_lines(st, width=120)
    assert lines[-1] == "Note: cells up to 2x the primitive cell hold 1 more: --magnetic-cell 2x"
    assert lines[0] == "Magnetic orderings of NiO.cif (Fm-3m, Ni 2 μB), this cell."


# --- the question -----------------------------------------------------------------------------------------------

def _render(req):
    if req is None:
        return "-> None"
    return "-> order=%s cell=%s pick=%r with_fm=%s with_nm=%s moments=%r" % (
        req.order, req.cell, req.pick, req.with_fm, req.with_nm, req.moments)


def _drive(source, grammar, answers):
    out = []
    queue = list(answers)

    def read_(prompt):
        a = queue.pop(0)
        out.append(prompt + a)
        return a
    req = cli.ask(source, "crystal" if grammar == "crystal" else "qe", grammar=grammar, read=read_, write=out.append,
                  reader=read)
    assert not queue
    return out + [_render(req)]


SCENARIOS = [("Enter alone", [""]), ("3, then y", ["3", "y"]), ("4, 2, all, n, n", ["4", "2", "all", "n", "n"]),
             ("4, 2, Enter at the pick prompt, then 3", ["4", "2", "", "3", "", ""]),
             ("6 with s", ["6", "s", "2", "", "-2", "-2", "y", ""])]


@pytest.mark.parametrize("grammar", ["crystal", "qe"])
def test_the_question_reproduces_the_transcripts(nio, tmp_path, grammar):
    path, _ = nio
    got = []
    for title, answers in SCENARIOS:
        if grammar == "crystal" and title == "6 with s":
            answers = answers + [""]        # Hold the starting net spin, CRYSTAL's last step: Enter
        got += ["== " + title] + _drive(path, grammar, answers)
    folder = [nio_file(tmp_path), p1_cif(tmp_path / "diamond.cif", _diamond())]
    got += ["== a folder, first 1"] + _drive(folder, grammar, ["4", "2", "first 1", "y", "n"])
    if grammar == "qe":
        got += ["== 4, b, 3, n"] + _drive(path, grammar, ["4", "b", "3", "n"])
    assert got == _gold("ask_%s.txt" % grammar)


def test_wrong_answers_repeat_the_prompt(nio):
    path, _ = nio
    lines = _drive(path, "crystal", ["9", "3", "maybe", "n"])
    assert lines[-6:] == ["Enter a number from 1 to 6.", "Select Magnetic order (1-6) [1]: 3",
                          "Also write the nonmagnetic calculation? [y/N] maybe", "Enter y or n.",
                          "Also write the nonmagnetic calculation? [y/N] n",
                          "-> order=ferromagnetic cell=this pick=None with_fm=False with_nm=False moments=None"]


def _diamond():
    from test_mag_a_enumeration import fcc_rows, fill
    return fill(fcc_rows(3.567), fcc_rows(3.567), [(6, [0, 0, 0]), (6, [3.567 / 4] * 3)])


# --- the flags, the request, the refusals -----------------------------------------------------------------------

def _parser():
    p = argparse.ArgumentParser(prog="mace convert")
    cli.add_arguments(p)
    return p


def test_the_flags_come_from_the_one_declaration(monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    p = _parser()
    flags = [a.option_strings[0] for a in p._actions if a.option_strings and a.option_strings[0] != "-h"]
    assert flags == [f.cli_flag for f in specs.FIELDS] + ["--magnetic-list"]
    helps = {a.option_strings[0]: a.help for a in p._actions if a.option_strings}
    assert all(helps[f.cli_flag] == f.help for f in specs.FIELDS[1:])
    assert helps["--magnetic-order"].startswith(specs.FIELDS[0].help + "; one of not-set, ")
    assert all(a.default is argparse.SUPPRESS for a in p._actions if a.option_strings and a.dest != "help")
    order = next(a for a in p._actions if a.option_strings == ["--magnetic-order"])
    assert order.choices == ("not-set", "nonmagnetic", "ferromagnetic", "antiferromagnetic", "ferrimagnetic",
                             "custom", "ask")
    assert all(len(line) <= 79 for line in p.format_help().splitlines())


def test_request_from():
    p = _parser()
    assert cli.request_from(p.parse_args([])) is None
    assert cli.request_from(p.parse_args([]), {"qe.ecutwfc": 40}) is None
    assert cli.request_from(p.parse_args(["--magnetic-order", "not-set"])) == "not-set"
    assert cli.request_from(p.parse_args(["--magnetic-order", "ask"])) == "ask"
    req = cli.request_from(p.parse_args(["--magnetic-order", "antiferromagnetic", "--magnetic-cell", "2x",
                                         "--magnetic-pick", "first:2", "--magnetic-with-fm",
                                         "--magnetic-moment", "Ni=2", "--magnetic-moment", "Fe=4,Co=3"]))
    assert req == study.Request(order="antiferromagnetic", cell="2x", pick="first:2", with_fm=True,
                                moments={"Ni": 2.0, "Fe": 4.0, "Co": 3.0})
    from_file = cli.request_from(p.parse_args([]), {"magnetic.order": "ferromagnetic", "magnetic.with_nm": True})
    assert from_file == study.Request(order="ferromagnetic", with_nm=True)
    over = cli.request_from(p.parse_args(["--magnetic-order", "nonmagnetic"]), {"magnetic_order": "ferromagnetic"})
    assert over == study.Request(order="nonmagnetic")


def test_conflicts():
    p = _parser()
    p.add_argument("--atomspin", default=None)
    p.add_argument("--qe-starting-magnetization", default=None)
    p.add_argument("--spin-polarized", dest="spin_polarized", action="store_true", default=None)
    p.add_argument("--no-spin-polarized", dest="spin_polarized", action="store_false")
    ns = p.parse_args(["--magnetic-order", "antiferromagnetic", "--atomspin", "1=1"])
    assert cli.conflicts(ns, "crystal") == "Magnetic order and Starting spins both set starting moments: give one"
    ns = p.parse_args(["--magnetic-order", "ferromagnetic", "--qe-starting-magnetization", "Ni=0.5"])
    assert cli.conflicts(ns, "qe") == "Magnetic order and Starting magnetization both set starting moments: give one"
    ns = p.parse_args(["--magnetic-order", "ferrimagnetic", "--no-spin-polarized"])
    assert cli.conflicts(ns, "crystal") == ("Magnetic order Ferrimagnetic needs a spin-polarized calculation: drop "
                                            "--no-spin-polarized, or choose Nonmagnetic")
    ns = p.parse_args(["--magnetic-order", "nonmagnetic", "--spin-polarized"])
    assert cli.conflicts(ns, "crystal") == texts.T25
    assert cli.conflicts(p.parse_args(["--magnetic-order", "nonmagnetic", "--no-spin-polarized"]), "qe") is None
    assert cli.conflicts(p.parse_args(["--no-spin-polarized"]), "qe") is None
    assert cli.conflicts(p.parse_args(["--magnetic-order", "not-set", "--atomspin", "1=1"]), "crystal") is None


# --- expand -----------------------------------------------------------------------------------------------------

def test_expand_writes_the_tree_and_records_the_inputs(nio, tmp_path):
    path, structure = nio
    calls, printed = [], []

    def run_one(mcif_path, folder, ordering):
        calls.append((mcif_path.name if mcif_path else None, folder.name, ordering["id"]))
        deck = folder / "NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12"
        deck.write_text("deck\n", encoding="utf-8")
        return [deck]
    req = study.Request(order="antiferromagnetic", cell="2x", pick="AFM-2", with_nm=True)
    out = cli.expand(structure, req, code="crystal", target=tmp_path, name="NiO", run_one=run_one,
                     write=printed.append, source=path)
    assert calls == [("NiO.mcif", "AFM-2", "AFM-2"), (None, "NM", "NM")]
    assert printed[:3] == _gold("list_NiO.txt")[:3]
    assert printed[-1] == ("Note: the options file does not keep the orderings AFM-2: they name atoms or list "
                           "positions of one structure.")
    data = json.loads((tmp_path / "NiO" / study.STUDY_FILE).read_text(encoding="utf-8"))
    assert [o["inputs"] for o in data["orderings"]] == [["AFM-2/NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12"],
                                                        ["NM/NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12"]]
    assert [p.name for p in (tmp_path / "NiO").iterdir()] and not out["plain"]
    # several fit and none is named: the table, then T-26, nothing written
    with pytest.raises(study.PickNeeded):
        cli.expand(structure, study.Request(order="antiferromagnetic", cell="2x"), code="crystal",
                   target=tmp_path / "none", name="NiO", run_one=run_one, write=printed.append, source=path)
    assert not (tmp_path / "none").exists()
    listed = cli.expand(structure, study.Request(order="antiferromagnetic", cell="2x"), code="crystal",
                        target=tmp_path / "list", name="NiO", run_one=run_one, write=printed.append, source=path,
                        list_only=True)
    assert listed["written"] == [] and not (tmp_path / "list").exists()


# --- folders ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    import numpy as np
    from mace.core.structure import Structure
    from test_mag_a_enumeration import nio as nio_cell, spinel
    d = tmp_path_factory.mktemp("folder")
    p1_cif(d / "Fe3O4.cif", spinel())
    nio_file(d)
    shutil.copy(REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif", d / "NiO_afm.mcif")
    p1_cif(d / "NiO_prim.cif", nio_cell("primitive"))
    rng = np.random.default_rng(20261125)
    rows = [[11.0, 0, 0], [0, 12.0, 0], [0, 0, 13.0]]
    carts = (rng.random((20, 3)) @ np.asarray(rows)).tolist()
    p1_cif(d / "big.cif", Structure.from_cell([25] * 20, carts, rows, pbc=(True, True, True)))
    p1_cif(d / "diamond.cif", _diamond())
    return d, sorted(d.iterdir())


RULE = dict(order="antiferromagnetic", cell="2x", pick="first:2", with_fm=True)


def test_the_folder_summary_is_the_specs_sample(folder, tmp_path):
    d, files = folder
    assert [f.name for f in files] == ["Fe3O4.cif", "NiO.cif", "NiO_afm.mcif", "NiO_prim.cif", "big.cif",
                                       "diamond.cif"]
    plan = cli.plan_folder(files, read=read, request=study.Request(**RULE), code="crystal")
    assert cli.folder_lines(plan, width=120) == _gold("folder_summary.txt")
    assert plan.inputs == 12 and plan.needs_pick == []
    assert all(len(line) <= 79 for line in cli.folder_lines(plan))
    ran, plain = [], []

    def run_one(mcif_path, folder_, ordering):
        ran.append((folder_.parent.name, folder_.name, mcif_path.name if mcif_path else None))

    def run_plain(*args, **kwargs):
        plain.append((args, kwargs))
    printed = []
    cli.expand_folder(plan, target=tmp_path, run_one=run_one, run_plain=run_plain, write=printed.append)
    assert printed == cli.folder_lines(plan)
    assert ran == [("Fe3O4", "FM", "Fe3O4.mcif"), ("Fe3O4", "AFM-1", "Fe3O4.mcif"), ("Fe3O4", "AFM-2", "Fe3O4.mcif"),
                   ("NiO", "FM", "NiO.mcif"), ("NiO", "AFM-1", "NiO.mcif"), ("NiO", "AFM-2", "NiO.mcif"),
                   ("NiO_prim", "FM", "NiO_prim.mcif"), ("NiO_prim", "AFM-1", "NiO_prim.mcif"),
                   ("NiO_prim", "AFM-2", "NiO_prim.mcif"), ("big", "FM", "big.mcif")]
    # diamond and the file with its own moments: exactly the call a run without the rule makes
    assert plain == [((d / "NiO_afm.mcif",), {}), ((d / "diamond.cif",), {})]


def test_this_cell_and_no_also_write(folder):
    d, files = folder
    this = cli.plan_folder(files, read=read, request=study.Request(**dict(RULE, cell="this")), code="crystal")
    prim = next(r for r in this.rows if r.file == "NiO_prim.cif")
    assert prim.text == "FM; nothing antiferromagnetic: no antiferromagnetic ordering fits this cell"
    bare = cli.plan_folder([d / "NiO_prim.cif"], read=read, request=study.Request(**dict(RULE, cell="this", with_fm=False)),
                           code="crystal")
    assert bare.rows[0].text == "nothing: no antiferromagnetic ordering fits this cell"
    assert bare.rows[0].status == "nothing" and bare.inputs == 0
    line = cli.folder_lines(bare, width=120)
    assert line[-2] == "  NiO_prim.cif     Ni        nothing: no antiferromagnetic ordering fits this cell"
    assert line[-1].startswith("This writes 0 inputs for 1 ") and line[-1].endswith(": 1 with nothing.")


def test_without_a_pick_rule_nothing_is_written(folder, tmp_path):
    d, files = folder
    plan = cli.plan_folder(files, read=read, request=study.Request(**dict(RULE, pick=None)), code="crystal")
    assert plan.needs_pick == ["Fe3O4.cif", "NiO.cif", "NiO_prim.cif"]
    lines = cli.folder_lines(plan, width=120)
    assert "  NiO.cif          Ni        2 orderings fit: none chosen" in lines
    assert not lines[-1].startswith("This writes")
    calls = []
    with pytest.raises(cli.FolderPickNeeded) as exc:
        cli.expand_folder(plan, target=tmp_path, run_one=lambda *a: calls.append(a),
                          run_plain=lambda *a: calls.append(a), write=lambda line: None)
    assert str(exc.value) == "name the ones to write with --magnetic-pick (all or first:N)"
    assert exc.value.files == ["Fe3O4.cif", "NiO.cif", "NiO_prim.cif"]
    assert calls == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("pick", ["AFM-1", "1,2"])
def test_ids_and_numbers_are_refused_for_a_folder(folder, pick):
    d, files = folder
    with pytest.raises(study.Refused) as exc:
        cli.plan_folder(files, read=read, request=study.Request(**dict(RULE, pick=pick)), code="crystal")
    assert str(exc.value) == "ids and numbers name the orderings of one structure: for a folder use all or first:N"


def test_the_ferromagnetic_entry_does_not_depend_on_the_cap(folder):
    d, files = folder
    plan = cli.plan_folder([d / "big.cif"], read=read, request=study.Request(order="ferromagnetic"), code="crystal")
    assert plan.rows[0].ids == ["FM"] and plan.rows[0].status == "orderings"
    fm = plan.rows[0].picked[0]
    assert fm["multiple"] == 1 and fm["up"] == 20 and fm["key"] and fm["fingerprint"]


# --- V1-MAG-b rows -----------------------------------------------------------------------------------------------

FILE_RULE = {"magnetic.order": "antiferromagnetic", "magnetic.cell": "this", "magnetic.pick": "first:1"}


def test_a_flag_wins_over_the_options_file_key_by_key():
    """V1-MAG-b-1: the file is the base and each flag replaces its own key."""
    p = _parser()
    got = cli.request_from(p.parse_args(["--magnetic-cell", "2x"]), FILE_RULE)
    assert got == study.Request(order="antiferromagnetic", cell="2x", pick="first:1")
    got = cli.request_from(p.parse_args(["--magnetic-order", "antiferromagnetic"]), FILE_RULE)
    assert got.pick == "first:1" and got.cell == "this"
    assert cli.request_from(p.parse_args(["--magnetic-pick", "all"]), FILE_RULE).pick == "all"
    crystal_file = {"magnetic_order": "ferromagnetic", "magnetic_with_nm": True}
    assert cli.request_from(p.parse_args(["--magnetic-order", "antiferromagnetic"]), crystal_file).with_nm is True
    assert cli.request_from(p.parse_args(["--magnetic-order", "not-set"]), FILE_RULE) == "not-set"
    assert cli.conflicts(p.parse_args(["--magnetic-cell", "2x"]), "qe", FILE_RULE) is None


@pytest.mark.parametrize("args,flag", [(["--magnetic-cell", "2x"], "--magnetic-cell"),
                                       (["--magnetic-pick", "all"], "--magnetic-pick"),
                                       (["--magnetic-with-fm"], "--magnetic-with-fm"),
                                       (["--magnetic-moment", "Ni=2"], "--magnetic-moment"),
                                       (["--magnetic-symprec", "1e-3"], "--magnetic-symprec"),
                                       (["--magnetic-list"], "--magnetic-list")])
def test_a_magnetic_flag_without_an_order_is_refused(args, flag):
    """V1-MAG-b-10: never dropped without a word."""
    ns = _parser().parse_args(args)
    assert cli.conflicts(ns, "crystal") == "%s needs --magnetic-order" % flag
    assert cli.conflicts(ns, "crystal", {"qe.ecutwfc": 40}) == "%s needs --magnetic-order" % flag


def test_help_lists_the_order_values(monkeypatch):
    """V1-MAG-b-11."""
    monkeypatch.setenv("COLUMNS", "80")
    text = _parser().format_help()
    import re
    flat = re.sub(r"-\s+", "-", " ".join(text.split()))
    for value in ("not-set", "nonmagnetic", "ferromagnetic", "antiferromagnetic", "ferrimagnetic", "custom", "ask"):
        assert value in flat.split("--magnetic-order ORDER")[-1].split("--magnetic-cell", 1)[0]
    assert all(len(line) <= 79 for line in text.splitlines())


def test_a_folder_is_written_whole_or_not_at_all(folder, tmp_path):
    """V1-MAG-b-2: an Exists in any file refuses the folder before any file or call."""
    d, files = folder
    pair = [d / "NiO.cif", d / "Fe3O4.cif"]
    rule = study.Request(order="antiferromagnetic", cell="this", pick="first:1")
    first = cli.plan_folder([d / "Fe3O4.cif"], read=read, request=rule, code="crystal")
    cli.expand_folder(first, target=tmp_path, run_one=lambda *a: None, run_plain=lambda *a: None,
                      write=lambda line: None)
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    plan = cli.plan_folder(pair, read=read, request=rule, code="crystal")
    calls = []
    with pytest.raises(study.Exists) as exc:
        cli.expand_folder(plan, target=tmp_path, run_one=lambda *a: calls.append(a),
                          run_plain=lambda *a: calls.append(a), write=lambda line: None)
    assert str(exc.value).startswith("Fe3O4.cif: AFM-1 is already written in ")
    assert calls == [] and sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before
    cli.expand_folder(plan, target=tmp_path, run_one=lambda *a: calls.append(a), run_plain=lambda *a: None,
                      write=lambda line: None, overwrite=True)
    assert [a[1].parent.name for a in calls] == ["NiO", "Fe3O4"]


@pytest.mark.parametrize("rule,sentence", [
    (dict(cell="supercell", supercell=[1, 1, 2]), "a supercell fits one structure: for a folder search this cell, 2x or 4x"),
    (dict(order="custom", cell="this", pick=None), "Custom names atoms of one structure: convert that file alone"),
    (dict(moments={"Ni1": 2}), "site and atom moments name atoms of one structure: for a folder give moments by element"),
    (dict(moments={3: 2}), "site and atom moments name atoms of one structure: for a folder give moments by element")])
def test_a_rule_for_one_structure_is_refused_for_a_folder(folder, rule, sentence):
    """V1-MAG-b-3 (e), mutation M8."""
    d, files = folder
    with pytest.raises(study.Refused) as exc:
        cli.plan_folder(files, read=read, request=study.Request(**dict(RULE, **rule)), code="crystal")
    assert str(exc.value) == sentence


def test_one_file_is_one_structure_and_one_input(folder):
    """V1-MAG-b-6: real plurals."""
    d, files = folder
    plan = cli.plan_folder([d / "big.cif"], read=read, request=study.Request(order="ferromagnetic"), code="crystal")
    lines = cli.folder_lines(plan, width=120)
    assert lines[0] == "Magnetic order for 1 structure: Ferromagnetic."
    assert lines[-1] == "This writes 1 input for 1 structure: 1 with orderings (1 input)."


def test_a_long_writes_list_is_cut_at_80_columns_with_its_count(tmp_path):
    """V1-MAG-b-7: NiO doubled along c, Ferrimagnetic, all, with both switches."""
    from test_mag_a_enumeration import nio as nio_cell
    path = p1_cif(tmp_path / "NiO_c2.cif", nio_cell("conventional_doubled_c"))
    rule = study.Request(order="ferrimagnetic", cell="this", pick="all", with_fm=True, with_nm=True)
    plan = cli.plan_folder([path], read=read, request=rule, code="crystal")
    n = len(plan.rows[0].ids)
    assert n == 11
    lines = cli.folder_lines(plan)
    assert all(len(line) <= 79 for line in lines)
    row = next(line for line in lines if line.startswith("  NiO_c2.cif"))
    assert "…, 11 in all" in row and row.split()[2] == "FM,"


def test_too_many_counts_what_the_rule_asked_for(tmp_path):
    """V1-MAG-b-9: the count is what pick refused: the listed orderings and the "also write" entries."""
    from test_mag_a_enumeration import nio as nio_cell
    path = p1_cif(tmp_path / "NiO_16.cif", nio_cell("conventional_1x2x2"))
    rule = study.Request(order="antiferromagnetic", cell="this", pick="all", with_fm=True)
    plan = cli.plan_folder([path], read=read, request=rule, code="crystal")
    listed = len(plan.rows[0].study.orderings)
    assert listed > 24
    assert plan.rows[0].text == ("FM; nothing antiferromagnetic: %d orderings, one run writes at most 24 per "
                                 "structure (use first:N)" % (listed + 1))
