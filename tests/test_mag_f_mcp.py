"""Magnetic order through MCP (MAG-SPEC §6.3, §6.4), every call through the real server (``mace_cli mcp`` over stdio).

- ``magnetic_orderings`` lists the orderings ``mace convert --magnetic-list`` prints, as ``Study.to_json()``
  without the preview: NiO.cif, antiferromagnetic in cells up to 2x the primitive cell gives AFM-1 (P4/mmm, type I)
  and AFM-2 (R-3m, type II), field by field the CLI's table; a code that carries no spin is refused with its reason.
- ``setup_d12_preview`` and ``setup_d12_write`` take ``magnetic`` (the CLI's switches by name): one deck per
  ordering in the study's folders, the study in the answer, the CLI's refusals (T-26 with the list, T-15); left out,
  the command passes ``--magnetic-order not-set`` and the deck is the one ``mace convert --batch`` writes.
- ``setup_code_options`` lists Quantum ESPRESSO's magnetic values and a grayed Magnetic order for LAMMPS with its
  reason; ``setup_code_preview`` passes ``--magnetic-order not-set`` when no magnetic value is given.
"""
import json
import os
import re
import shutil

import pytest

from mace.magnetic import texts
from mace.workflow.planner import WorkflowPlanner
from test_mag_b_study import NIO_CIF
from test_mcp_codes import _cli_env, _cli_written, _error, _listing, _mace, _ok, root, server  # noqa: F401

pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

#: the options of the workflow planner's default CIF conversion, as an SP (spin-polarized HSE06-D3)
OPTIONS = WorkflowPlanner.enter_cif_config("SP")
AFM_2X = {"order": "antiferromagnetic", "cell": "2x"}
#: MAG-SPEC §3.8 A (two independent enumerations): NiO's antiferromagnetic orderings up to 2x the primitive cell
EXPECTED = [("AFM-1", "P4/mmm", 123, 16, "ferromagnetic (001) planes, alternating (type I)"),
            ("AFM-2", "R-3m", 166, 12, "ferromagnetic (111) planes, alternating (type II)")]


@pytest.fixture
def nio(root):
    (root / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    return root / "NiO.cif"


# --- the orderings ---------------------------------------------------------------------------------------------------

def test_the_orderings_of_nio_up_to_2x(server, nio):
    sc = _ok(server.call("magnetic_orderings", {"structure": "NiO.cif", **AFM_2X}))
    assert sc["schema"] == "mace.magnetic-orderings/1"
    assert sc["asks"] == ["Ni"]
    assert (sc["parent"]["symbol"], sc["parent"]["number"]) == ("Fm-3m", 225)
    got = [(o["id"], o["symmetry"]["symbol"], o["symmetry"]["number"], o["symmetry"]["operations"],
            o["description"]) for o in sc["orderings"]]
    assert got == EXPECTED
    assert all(o["class"] == "antiferromagnetic" and o["compensated"] == "symmetry" and o["multiple"] == 2
               and (o["up"], o["down"]) == (1, 1) for o in sc["orderings"])
    assert not any("preview" in o for o in sc["orderings"])
    assert sc["counts"]["antiferromagnetic"] == 2


def test_the_orderings_are_the_cli_table_field_by_field(server, nio, tmp_path):
    sc = _ok(server.call("magnetic_orderings", {"structure": "NiO.cif", **AFM_2X}))
    work = tmp_path / "cli"
    work.mkdir()
    shutil.copyfile(nio, work / "NiO.cif")
    (work / "cif2d12_options.json").write_text(json.dumps(OPTIONS))
    p = _mace(_cli_env(tmp_path, COLUMNS="200"), "convert", "--batch", "--magnetic-order", "antiferromagnetic",
              "--magnetic-cell", "2x", "--magnetic-list", cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    lines = p.stdout.splitlines()
    assert sorted(x.name for x in work.iterdir()) == ["NiO.cif", "cif2d12_options.json"]   # it writes nothing
    rows = [x for x in lines if re.match(r"^\s*\d+: ", x)]
    # the table lists the ferromagnetic state first (its numbers count it); the answer lists the asked class
    assert [re.match(r"^\s*\d+: (\S+)", x).group(1) for x in rows] == ["FM"] + [o["id"] for o in sc["orderings"]]
    for k, (row, o) in enumerate(zip(rows[1:], sc["orderings"]), 2):
        number, ident, rest = re.match(r"^\s*(\d+): (\S+)\s+(.*)$", row).groups()
        assert (int(number), ident) == (k, o["id"]), row
        assert "%d up %d down" % (o["up"], o["down"]) in rest, row
        assert "%s (%d)" % (o["symmetry"]["symbol"], o["symmetry"]["number"]) in rest, row
        assert re.search(r"\b%dx\b" % o["multiple"], rest), row
        assert rest.rstrip().endswith(o["description"]), row
    head = next(x for x in lines if x.startswith("Magnetic orderings of NiO.cif"))
    assert "(%s, " % sc["parent"]["symbol"] in head
    assert texts.TABLE["note"] in p.stdout


def test_a_code_without_spin_is_refused_with_its_reason(server, nio):
    text = _error(server.call("magnetic_orderings", {"structure": "NiO.cif", "code": "lammps",
                                                     "order": "ferromagnetic"}))
    assert texts.GRAYED_LAMMPS in text


def test_the_tool_is_listed_with_its_arguments(server):
    tools = {t["name"]: t for t in server.request("tools/list", {})["result"]["tools"]}
    t = tools["magnetic_orderings"]
    assert sorted(t["inputSchema"]["properties"]) == ["cell", "code", "moments", "order", "structure", "supercell",
                                                      "symprec"]
    assert sorted(t["inputSchema"]["required"]) == ["order", "structure"]
    assert t["annotations"]["readOnlyHint"] is True
    for name in ("setup_d12_preview", "setup_d12_write"):
        assert tools[name]["inputSchema"]["properties"]["magnetic"]["type"] == "object"


# --- the CRYSTAL deck tools ------------------------------------------------------------------------------------------

def _decks(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.d12"))


def test_the_write_tool_writes_one_deck_per_ordering(server, nio, root):
    args = {"structure": "NiO.cif", "options": OPTIONS,
            "magnetic": {**AFM_2X, "pick": "all", "with_fm": True}}
    sc = _ok(server.call("setup_d12_write", args, timeout=600))
    decks = _decks(root)
    assert [d.split("/")[:2] for d in decks] == [["NiO", "AFM-1"], ["NiO", "AFM-2"], ["NiO", "FM"]], decks
    assert sorted(d["path"] for d in sc["decks"]) == decks
    mag = sc["magnetic"]
    assert mag["folder"] == "NiO" and mag["study"]
    assert [o["id"] for o in mag["orderings"]] == ["FM", "AFM-1", "AFM-2"]
    for o in mag["orderings"]:
        assert o["structure"] == "%s/NiO.mcif" % o["id"] and len(o["inputs"]) == 1 and o["inputs"][0].endswith(".d12")
        assert (root / "NiO" / o["structure"]).is_file()
    assert "NiO/magnetic_orderings.json" in sc["written"]
    assert "--magnetic-order antiferromagnetic" in sc["command"] and "--magnetic-pick all" in sc["command"]
    for d in decks:
        assert "ATOMSPIN" in (root / d).read_text()


def test_the_preview_lists_three_inputs_and_writes_nothing(server, nio, root):
    before = _listing(root)
    sc = _ok(server.call("setup_d12_preview", {"structure": "NiO.cif", "options": OPTIONS,
                                               "magnetic": {**AFM_2X, "pick": "all", "with_fm": True}}, timeout=600))
    assert _listing(root) == before
    names = [d["name"] for d in sc["decks"]]
    assert [n.split("/")[:2] for n in names] == [["NiO", "FM"], ["NiO", "AFM-1"], ["NiO", "AFM-2"]], names
    assert all("ATOMSPIN" in d["text"] for d in sc["decks"])
    assert [o["id"] for o in sc["magnetic"]["orderings"]] == ["FM", "AFM-1", "AFM-2"]
    assert sc["magnetic"]["folder"] == "NiO"


def test_several_orderings_and_no_pick_is_refused_with_the_list(server, nio, root):
    before = _listing(root)
    r = server.call("setup_d12_write", {"structure": "NiO.cif", "options": OPTIONS, "magnetic": AFM_2X})
    assert r["isError"] and r["content"][0]["text"].startswith(texts.T26.format(n=2)), r["content"][0]["text"]
    assert [o["id"] for o in r["structuredContent"]["orderings"]] == ["AFM-1", "AFM-2"]
    assert _listing(root) == before


def test_magnetic_with_starting_spins_is_refused(server, nio, root):
    before = _listing(root)
    text = _error(server.call("setup_d12_write", {"structure": "NiO.cif", "options": OPTIONS,
                                                  "magnetic": {"order": "ferromagnetic"},
                                                  "charged": {"atomspin": {"Ni": 1}}}))
    assert texts.T15.format(other="Starting spins") in text, text
    assert _listing(root) == before


def test_without_magnetic_the_deck_is_the_cli_s_and_the_question_is_never_met(server, nio, root, tmp_path):
    pv = _ok(server.call("setup_d12_preview", {"structure": "NiO.cif", "options": OPTIONS}, timeout=300))
    assert "magnetic" not in pv
    w = _ok(server.call("setup_d12_write", {"structure": "NiO.cif", "options": OPTIONS, "output_dir": "w"},
                        timeout=300))
    assert w["command"].endswith("--magnetic-order not-set"), w["command"]
    assert "magnetic" not in w
    # the same deck as mace convert --batch with the template's options and no magnetic flag
    work = tmp_path / "plain"
    work.mkdir()
    shutil.copyfile(nio, work / "NiO.cif")
    opts = tmp_path / "opts.json"
    opts.write_text(json.dumps(OPTIONS))
    p = _mace(_cli_env(tmp_path), "convert", "--batch", "--options_file", str(opts), "--cif_dir", str(work),
              "--output_dir", str(work), cwd=work)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    (deck,) = sorted(work.glob("*.d12"))
    assert [d["name"] for d in pv["decks"]] == [deck.name]
    assert pv["decks"][0]["text"] == deck.read_text()
    assert (root / "w" / deck.name).read_text() == deck.read_text()


# --- the other codes -------------------------------------------------------------------------------------------------

def test_the_options_list_the_magnetic_values_and_lammps_grays_its_order(server, nio):
    qe = _ok(server.call("setup_code_options", {"code": "qe", "structure": "NiO.cif", "calc_type": "SP"}))
    assert sorted(k for k in qe["values_schema"]["properties"] if k.startswith("magnetic_")) == [
        "magnetic_cell", "magnetic_moments", "magnetic_order", "magnetic_pick", "magnetic_supercell",
        "magnetic_symprec", "magnetic_with_fm", "magnetic_with_nm"]
    assert not any("offered" in f for f in qe["fields"] if f["key"].startswith("magnetic."))
    lmp = _ok(server.call("setup_code_options", {"code": "lammps", "structure": "NiO.cif", "calc_type": "SP"}))
    assert not [k for k in lmp["values_schema"]["properties"] if k.startswith("magnetic")]
    (row,) = [f for f in lmp["fields"] if f["key"].startswith("magnetic.")]
    assert row["name"] == "magnetic_order" and row["offered"] is False and row["reason"] == texts.GRAYED_LAMMPS


def test_the_qe_preview_passes_not_set_and_writes_the_cli_s_input(server, nio, tmp_path):
    sc = _ok(server.call("setup_code_preview", {"code": "qe", "structure": "NiO.cif", "calc_type": "SP"},
                         timeout=600))
    assert sc["command"] == "mace convert --code qe --batch NiO.cif --magnetic-order not-set --calc-type SP"
    p, written = _cli_written(tmp_path, "qe", nio, "--calc-type", "SP")
    assert p.returncode == 0, p.stdout + p.stderr
    (inp,) = [n for n in written if n.endswith(".pwi")]
    assert sc["input"] == inp and sc["text"] == written[inp]


QE_AFM = {"magnetic_order": "antiferromagnetic", "magnetic_cell": "2x", "magnetic_pick": "all", "magnetic_with_fm": True}


def test_the_qe_write_with_a_magnetic_order_writes_the_study(server, nio, root, tmp_path):
    """``setup_code_write`` with magnetic values writes what ``mace convert --code qe`` writes: under ``NiO/`` the study
    file and one folder per ordering with its magnetic CIF and input; ``written`` lists every file and the answer
    carries the study."""
    before = _listing(root)
    sc = _ok(server.call("setup_code_write", {"structure": "NiO.cif", "code": "qe", "calc_type": "SP",
                                              "values": QE_AFM}, timeout=600))
    new = sorted(n for n in set(_listing(root)) - set(before) if (root / n).is_file())
    work = tmp_path / "cli"
    work.mkdir()
    shutil.copyfile(nio, work / "NiO.cif")
    p = _mace(_cli_env(tmp_path), "convert", "--code", "qe", "--batch", "NiO.cif", "--calc-type", "SP",
              "--magnetic-order", "antiferromagnetic", "--magnetic-cell", "2x", "--magnetic-pick", "all",
              "--magnetic-with-fm", cwd=work)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    cli = sorted(x.relative_to(work).as_posix() for x in (work / "NiO").rglob("*") if x.is_file())
    assert [n for n in new if n.startswith("NiO/")] == cli, (new, cli)
    assert "NiO/magnetic_orderings.json" in new and sorted(sc["written"]) == new, (sc["written"], new)
    mag = sc["magnetic"]
    assert mag["folder"] == "NiO" and [o["id"] for o in mag["orderings"]] == ["FM", "AFM-1", "AFM-2"]
    for o in mag["orderings"]:
        assert o["inputs"] and all((root / "NiO" / i).is_file() for i in o["inputs"]), o
        assert (root / "NiO" / o["structure"]).is_file(), o
    assert sc["input"] in new, sc["input"]


def test_a_second_magnetic_write_asks_before_it_replaces_and_names_the_served_folder(server, nio, root):
    """The same magnetic write again: the tool asks before it replaces, as for any other file (its ``confirm``), naming
    the files in the served folder and never its own staging folder; with ``confirm`` the orderings are written again
    under their ids, the input edited by hand goes back to what the tool wrote."""
    args = {"structure": "NiO.cif", "code": "qe", "calc_type": "SP", "values": QE_AFM}
    first = _ok(server.call("setup_code_write", args, timeout=600))
    fm = next(w for w in first["written"] if w.startswith("NiO/FM/") and w.endswith(".pwi"))
    wrote = (root / fm).read_text(encoding="utf-8")
    edited = wrote + "! edited by hand\n"
    (root / fm).write_text(edited, encoding="utf-8")
    again = server.call("setup_code_write", args, timeout=600)
    text = json.dumps(again)
    assert again["isError"] and (again.get("structuredContent") or {}).get("confirmation_required") is True, text[:2000]
    assert fm in again["structuredContent"]["preview"]["existing"], again["structuredContent"]["preview"]
    assert ".mace-input" not in text, text[:2000]
    assert (root / fm).read_text(encoding="utf-8") == edited                 # nothing replaced without confirm
    done = _ok(server.call("setup_code_write", dict(args, confirm=True), timeout=600))
    assert fm in done["replaced"] and (root / fm).read_text(encoding="utf-8") == wrote, done["replaced"]
    assert [o["id"] for o in done["magnetic"]["orderings"]] == ["FM", "AFM-1", "AFM-2"]
    assert not [n for n in _listing(root) if ".mace-input" in n], _listing(root)
