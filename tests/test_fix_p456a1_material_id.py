"""FIX-P456a1 (F456-05): a run's final structure keeps its run's material id on every route that takes an id from a
file name. QE and LAMMPS write ``<run>.final.cif`` and ``<run>.final.extxyz`` beside a finished run; MACE's ``.final``
mark (where it ends the name or stands before ``_``, as in the CRYSTAL deck ``mace convert --cif-dir`` writes from
such a CIF) is not part of the material when the name without it is in MACE's naming grammar.

Independent sources (V2):
- each final structure's run id: the run record beside it (``<run>.mace.json``, ``material_id``), written by the run
  that wrote the structure;
- the names that keep their id: v1.1.6's ``create_material_id_from_file`` (``materials.py:1604``, ``Path.stem`` and
  the legacy split) and its Workflow builder list (``gui/workflow_build.py:158``) run on each name (FIX-P456a1 step
  0.4): ``x.final.cif`` → ``x.final``, ``myMOF.final_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12`` →
  ``myMOF.final``, ``foo_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12`` → ``foo``;
- the run names written: ``mace convert --code lammps`` names a run ``<material>_ff_lmp_<calc>_<force field>``
  (``test_cli_code_lammps``'s suite runs, e.g. ``diamond_ff_lmp_sp_UFF4MOF``); CRYSTAL's deck name is the CIF's stem
  and the deck's own words (``…_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12``, the transcript of the base run).
"""
import json
import re
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import child_env, mace

SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND_FINAL = SUITE / "qe" / "2-dense-3d" / "diamond" / "OPT-atoms-only" / \
    "diamond_dft_qe_opt_HSE06-D3_pdnc04.final.cif"
#: MACE-written final structures whose run name is not in MACE's grammar: their id is the name's (``graphene_sp.final``
#: here, as on 1.1.6's rule), on every route alike; the run's own id (its record's) is an open row of FIX-P456a1
NON_GRAMMAR = {"graphene_sp.final.cif", "graphene_sp.final.extxyz"}
#: 1.1.6's ids (step 0.4: v1.1.6's create_material_id_from_file and Workflow builder list on each name)
KEPT = {"x.final.cif": "x.final", "myMOF.final.cif": "myMOF.final",
        "myMOF.final_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12": "myMOF.final",
        "foo_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12": "foo",
        "test1_opt_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12": "test1",
        "x.final_opt.cif": "x.final", "a.final.b.cif": "a.final.b"}


def _finals():
    return sorted(SUITE.rglob("*.final.*"))


def _record_id(final: Path) -> str:
    run = final.name[:final.name.index(".final.")]
    return json.loads((final.parent / (run + ".mace.json")).read_text(encoding="utf-8"))["material_id"]


def _ids(name: str):
    """The id of ``name`` on each route that takes one from a file name: the database's and the CLI's
    (``mace.core.identity``), the Workflow builder's list and the workflow CIF route's step folder."""
    from mace.core.identity import material_id_from_file
    from mace.database.materials import create_material_id_from_file
    from mace.gui import workflow_build
    from mace.workflow.executor import WorkflowExecutor
    return {"materials": create_material_id_from_file(name), "identity": material_id_from_file(name),
            "workflow builder": workflow_build._material_id(Path(name)),
            "workflow executor": WorkflowExecutor.create_material_id_from_file(None, Path(name))}


def test_every_final_structure_of_the_suite_has_its_runs_id():
    finals = _finals()
    assert finals and {p.name for p in finals} >= NON_GRAMMAR
    bad = []
    for p in finals:
        want = p.name[:-len("".join(p.suffixes))] + ".final" if p.name in NON_GRAMMAR else _record_id(p)
        got = _ids(str(p))
        if set(got.values()) != {want}:
            bad.append((p.relative_to(SUITE).as_posix(), want, got))
    print("%d final structures" % len(finals))
    assert not bad, bad


def test_the_crystal_deck_written_from_a_final_structure_has_its_runs_id():
    deck = DIAMOND_FINAL.name[:-len(".cif")] + "_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"
    assert set(_ids(deck).values()) == {_record_id(DIAMOND_FINAL)} == {"diamond"}


@pytest.mark.parametrize("name", sorted(KEPT))
def test_a_name_outside_the_grammar_keeps_its_116_id(name):
    assert set(_ids(name).values()) == {KEPT[name]}


def _copied(tmp_path, sub):
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    work = tmp_path / sub
    work.mkdir()
    shutil.copy2(DIAMOND_FINAL, work / DIAMOND_FINAL.name)
    return work


def test_convert_code_lammps_names_the_run_by_its_material(tmp_path):
    work = _copied(tmp_path, "lmp")
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "SP", DIAMOND_FINAL.name,
                cwd=work)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    written = sorted(p.name for p in work.iterdir() if p.name != DIAMOND_FINAL.name)
    assert written == ["diamond_ff_lmp_sp_UFF4MOF.data", "diamond_ff_lmp_sp_UFF4MOF.lmp",
                       "diamond_ff_lmp_sp_UFF4MOF.mace.json"], written
    record = json.loads((work / "diamond_ff_lmp_sp_UFF4MOF.mace.json").read_text(encoding="utf-8"))
    assert record["material_id"] == "diamond"


def test_convert_cif_dir_writes_a_deck_of_the_runs_material(tmp_path):
    from mace.core.identity import material_id_from_file
    work = _copied(tmp_path, "cry")
    proc = mace(child_env(tmp_path), "convert", "--cif-dir", ".", cwd=work, stdin="\n" * 200)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    decks = sorted(p.name for p in work.glob("*.d12"))
    assert decks == [DIAMOND_FINAL.name[:-len(".cif")] + "_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12"], decks
    assert material_id_from_file(decks[0]) == "diamond"
    assert re.search(r"\[OK\] Created \./%s" % re.escape(decks[0]), proc.stdout), proc.stdout[-2000:]


class _St:
    """What GUI Setup's code routes read of the server state in-process: the root, resolve, rel."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel, must_exist=True):
        return (self.root / rel).resolve()

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


class _Handler:
    def __init__(self, st):
        self.state, self.headers, self.out = st, {}, None

    def _json(self, obj, status=200, timing=""):
        self.out = (status, json.loads(json.dumps(obj)))

    def _error(self, status, message):
        self.out = (status, {"error": message})


def test_gui_setup_code_pane_writes_the_runs_material(tmp_path):
    """GUI Setup's code pane on the final structure: its command (``setup/code/command``) is the CLI's, and that
    command, run as the pane's Write runs it (a ``mace convert`` child), names the run by its material."""
    from mace.gui import code_setup
    work = _copied(tmp_path, "gui")
    h = _Handler(_St(work))
    code_setup.command_route(h, {"selection": {"code": "lammps", "calc_type": "SP"}, "values": {},
                                 "path": DIAMOND_FINAL.name})
    status, cmd = h.out
    assert status == 200, cmd
    argv = cmd["argv"]
    assert argv[:2] == ["convert", "--code"] and DIAMOND_FINAL.name in argv, argv
    proc = mace(child_env(tmp_path), *argv, cwd=work)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert sorted(p.name for p in work.iterdir() if p.name.startswith("diamond_ff_lmp_sp_UFF4MOF")) == [
        "diamond_ff_lmp_sp_UFF4MOF.data", "diamond_ff_lmp_sp_UFF4MOF.lmp", "diamond_ff_lmp_sp_UFF4MOF.mace.json"]
