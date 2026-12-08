"""S-34 (U-398, U-399, U-401; UXR-CLI-134, -135, -137): answers of the real ``mace mcp`` over stdio that 1.1.6 gave
as successes.

- ``workflow_status`` with an unknown id and ``calc_run`` with a failed command answer as errors (``isError``): the
  sentence is ``structuredContent.error``; ``calc_run``'s stderr tail, which 1.1.6 put under ``error``, is under
  ``stderr`` (the listed change's renamed key);
- ``output_summary`` refuses a file that is not a run's output, as ``setup_next_options`` does;
- ``structure_vacuum`` answers the repeats it wrote, with a note for a structure periodic in three directions.

Sources of the expected values: the brief's sentences; ``mace workflow --status``'s and ``mace calc``'s own texts
as the server's commands print them (step 0, ``keep/x/p0-base.txt``)."""
import pytest

import test_mcp_server as M


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "NaCl.cif").write_text(M.NACL_CIF)
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    c.root = root
    yield c
    assert c.close() == 0


def test_workflow_status_of_an_unknown_id_is_an_error(client):
    r = client.call("workflow_status", {"workflow_id": "nope"})
    assert r["isError"] is True, r
    sc = r["structuredContent"]
    assert sc["error"].startswith("no plan of nope in ") and sc["error"].endswith("(workflows here: none)"), sc
    assert sc["ok"] is False
    assert r["content"][0]["text"].startswith(sc["error"])


def test_calc_run_that_fails_is_an_error_with_its_stderr(client):
    r = client.call("calc_run", {"path": "NaCl.cif", "task": "sp", "backend": "nope"})
    assert r["isError"] is True, r
    sc = r["structuredContent"]
    assert sc["error"] == "mace calc: error: no calculator backend 'nope'; known: uff, eqeq, xtb, dftb, mlip", sc
    assert sc["exit_code"] == 2 and sc["output"] == ""
    assert sc["stderr"].rstrip("\n").endswith(sc["error"])
    assert sorted(p.name for p in client.root.iterdir()) == ["NaCl.cif"]


def test_output_summary_refuses_a_file_that_is_no_output(client):
    r = client.call("output_summary", {"path": "NaCl.cif"})
    assert r["isError"] is True, r
    assert r["content"][0]["text"] == ("NaCl.cif is not a run's output (a CRYSTAL .out, a Quantum ESPRESSO .pwo, "
                                       "a LAMMPS log).")


def test_output_summary_still_reads_a_crystal_output_without_its_banner(client):
    """examples/gui/outputs/Si_sp.out starts at "EEEEEEEEEE STARTING  DATE" (no banner, so no code claims it by its
    head); it is the default code's output by its name and 1.1.6 summarized it: it is not refused."""
    import shutil
    shutil.copyfile(M.REPO_ROOT / "examples" / "gui" / "outputs" / "Si_sp.out", client.root / "Si_sp.out")
    r = client.call("output_summary", {"path": "Si_sp.out"})
    assert r["isError"] is False, r
    assert r["structuredContent"]["status"] == "completesp"


@pytest.mark.parametrize("args, written, n_atoms, repeats", [
    ({"path": "NaCl.cif"}, "NaCl_2x2x2.cif", 64, [2, 2, 2]),
    ({"path": "NaCl.cif", "n1": 3, "n2": 1, "n3": 2}, "NaCl_3x1x2.cif", 48, [3, 1, 2]),
    ({"path": "water.xyz", "n1": 2, "vacuum": "crystal"}, "water_2x1x1.xyz", 6, [2, 1, 1]),
])
def test_structure_vacuum_answers_the_repeats_it_wrote(client, args, written, n_atoms, repeats):
    pytest.importorskip("ase")
    (client.root / "water.xyz").write_text(M.WATER_XYZ)
    r = client.call("structure_vacuum", args)
    assert not r["isError"], r
    out = r["structuredContent"]
    assert out["written"]["path"] == written and out["n_atoms"] == n_atoms
    assert out["repeats"] == repeats


def test_structure_vacuum_notes_a_structure_periodic_in_three_directions(client):
    """U-401's note (not part of S-34): a crystal is repeated as a crystal; nothing is added along any axis
    (``vacuum_vectors`` stays null), so the note says that, not an axis."""
    pytest.importorskip("ase")
    out = client.call("structure_vacuum", {"path": "NaCl.cif"})["structuredContent"]
    assert out["note"] == "this structure is periodic in three directions; it was repeated as a crystal and no " \
                          "vacuum was added"
    assert out["vacuum_vectors"] is None
    (client.root / "water.xyz").write_text(M.WATER_XYZ)
    out = client.call("structure_vacuum", {"path": "water.xyz", "n1": 2, "vacuum": "crystal"})["structuredContent"]
    assert "note" not in out
