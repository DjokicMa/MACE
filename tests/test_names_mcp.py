"""MCP's deck write keeps the folder's record of names as ``mace convert`` keeps it.

``setup_d12_write`` from a CIF into an output folder records which CIF wrote each deck (``.mace_names.json``,
``mace.core.names.record``). A second CIF of the same name from another folder (another structure) does not
replace that deck: as ``mace convert --cif-dir B --output-dir out`` does, its deck takes a run name of its own
(``rock_NaCl``), the answer carries the names rows and the note, and nothing asks to replace anything. The same
CIF written again still asks before it replaces its own deck. ``setup_code_write`` (Quantum ESPRESSO, LAMMPS) keeps
the record too, and refuses (T-N8) to replace a file the record gives to another structure. Real tool calls over
stdio (``test_mcp_server.Client``).
"""
import json
import shutil

import pytest

from conftest import REPO_ROOT
from test_mcp_codes import _base_env
from test_mcp_server import TRANSPORT, Client

STRUCTURES = REPO_ROOT / "examples" / "gui" / "structures"
OPTIONS = json.loads((REPO_ROOT / "tests" / "data" / "names" / "batch_old" / "options" / "g1_options.json").read_text())


@pytest.fixture
def root(tmp_path):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    r = tmp_path / "root"
    for name in ("MgO", "NaCl"):
        (r / name).mkdir(parents=True)
        shutil.copyfile(STRUCTURES / f"{name}.cif", r / name / "rock.cif")
    return r


@pytest.fixture
def client(root, tmp_path):
    c = Client(root, "--transport", TRANSPORT, env=_base_env(tmp_path))
    c.initialize()
    yield c
    assert c.close() == 0


def write(client, folder, **more):
    return client.call("setup_d12_write", {"structure": f"{folder}/rock.cif", "options": OPTIONS,
                                           "output_dir": "out", **more})


def ok(r):
    assert not r["isError"], r["content"][0]["text"]
    return r["structuredContent"]


def test_another_structure_of_the_same_name_is_written_apart(client, root):
    first = ok(write(client, "MgO"))
    deck = first["decks"][0]["path"]
    mgo = (root / deck).read_text()
    assert " 12 " in mgo or "\n12 " in mgo
    second = ok(write(client, "NaCl", confirm=True))
    assert (root / deck).read_text() == mgo                       # MgO's deck is not replaced
    made = second["decks"][0]["path"]
    assert made != deck and made.startswith("out/rock_NaCl_") and made[len("out/rock_NaCl"):] == deck[len("out/rock"):]
    assert "\n11 " in (root / made).read_text() or " 11 " in (root / made).read_text()
    assert second["replaced"] == []
    assert [(n["file"].replace("\\", "/").split("/")[-2:], n["runs_as"]) for n in second["names"]] == [
        (["NaCl", "rock.cif"], "rock_NaCl")]
    assert f"Note: {deck} was written from MgO/rock.cif; NaCl/rock.cif is written as {made}" in second["notes"]


def test_the_record_names_each_deck_and_the_same_cif_still_asks(client, root):
    deck = ok(write(client, "MgO"))["decks"][0]["path"]
    record = json.loads((root / "out" / ".mace_names.json").read_text())
    assert record["names"][deck[len("out/"):]]["source"] == "../MgO/rock.cif"
    again = write(client, "MgO")
    assert again["isError"] and again["structuredContent"]["confirmation_required"] is True
    assert again["structuredContent"]["preview"]["existing"] == [deck]


@pytest.mark.parametrize("code, suffix", [("qe", ".pwi"), ("lammps", ".lmp")])
def test_another_structure_never_replaces_an_input_of_another_code(client, root, code, suffix):
    args = {"code": code, "calc_type": "SP", "output_dir": "out"}
    first = ok(client.call("setup_code_write", dict(args, structure="MgO/rock.cif")))
    made = first["input"]
    assert made.endswith(suffix) and (root / "out" / ".mace_names.json").is_file()
    text = (root / made).read_text()
    r = client.call("setup_code_write", dict(args, structure="NaCl/rock.cif", confirm=True))
    assert r["isError"]
    name = made[len("out/"):]
    assert r["content"][0]["text"] == (f"MgO/rock.cif and NaCl/rock.cif would both write {name} in out: NaCl/rock.cif "
                                       "is not written. Write it into another output_dir, or rename one of them.")
    assert (root / made).read_text() == text
    assert ok(client.call("setup_code_write", dict(args, structure="MgO/rock.cif", confirm=True)))["replaced"]
