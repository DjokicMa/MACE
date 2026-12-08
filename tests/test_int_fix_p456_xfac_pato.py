"""F456-188 (option (a) of the ruling of 2026-11-20): an XFAC deck of the superposition of atomic densities (PATO) is named
``<base>_xfac_pato.d3``, so it no longer replaces the SCF density's ``<base>_xfac.d3`` without a word.

Both decks of one parent were ``<base>_xfac.d3``: the second ``mace opt2d3`` replaced the first. The PATO deck now
has its own name, as the charge density's ``<base>_charge_pato.d3`` has, and every route that reads opt2d3's deck
names knows it: opt2d3 itself (the deck and its wavefunction copy), the workflow engine's search for the deck it
asked for, ``mace run``'s parent match, the GUI's related files and a properties run's parent output, the resource
suggestion's parent output, the PXRD reader's parent SCF, and the material id of the run's names.
"""
import json
import lzma
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
SP = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "SP"


def _parent(tmp_path):
    out = tmp_path / "diamond_sp.out"
    out.write_bytes(lzma.decompress((SP / "diamond_sp.out.xz").read_bytes()))
    shutil.copyfile(SP / "diamond_sp.d12", tmp_path / "diamond_sp.d12")
    (tmp_path / "diamond_sp.f9").write_bytes(b"x")
    return out


def _xfac(tmp_path, density):
    cfg = tmp_path / f"{density}.json"
    cfg.write_text(json.dumps({"version": "1.0", "type": "d3_configuration", "calculation_type": "XFAC",
                               "configuration": {"calculation_type": "XFAC", "density": density}}))
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d3", "-i", "diamond_sp.out", "-t", "XFAC",
                           "--config-file", cfg.name, "--non-interactive"], cwd=tmp_path, capture_output=True, text=True,
                          timeout=170)


def test_opt2d3_writes_the_pato_deck_beside_the_scf_one(tmp_path):
    _parent(tmp_path)
    assert _xfac(tmp_path, "scf").returncode == 0
    scf = (tmp_path / "diamond_xfac.d3").read_text()
    r = _xfac(tmp_path, "pato")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "diamond_xfac.d3").read_text() == scf          # not replaced
    assert (tmp_path / "diamond_xfac_pato.d3").read_text().split("\n")[:2] == ["PATO", "0 0"]
    assert (tmp_path / "diamond_xfac_pato.f9").is_file()               # its wavefunction under its own name
    assert "diamond_xfac_pato.d3" in r.stdout


def test_mace_run_matches_the_pato_deck_to_its_parent():
    from mace.submission.local_run import parent_matches
    assert parent_matches("diamond_sp", "diamond_xfac_pato") and parent_matches("diamond_sp", "diamond_xfac")


def test_the_gui_reads_the_material_and_the_parent_output(tmp_path):
    from mace.gui import filekind, related
    assert related.material_of("diamond_xfac_pato") == "diamond"
    assert "_xfac_pato" in filekind._PROPS_STEP_SUFFIXES
    i = filekind._PROPS_STEP_SUFFIXES
    assert i.index("_xfac_pato") < i.index("_xfac")


def test_the_resource_suggestion_finds_the_parent_output(tmp_path):
    from mace.submission import resources_suggest as R
    _parent(tmp_path)
    deck = tmp_path / "diamond_sp_xfac_pato.d3"
    deck.write_text("PATO\n0 0\nXFAC\n-4 1\nEND\nEND\n")
    assert R.find_size_out(deck) == tmp_path / "diamond_sp.out"


def test_the_pxrd_reader_finds_the_parent_scf(tmp_path):
    from mace.codes.crystal.properties import xfac
    _parent(tmp_path)
    assert xfac._parent_scf(tmp_path / "diamond_xfac_pato.out") == tmp_path / "diamond_sp.out"


def test_the_workflow_engine_finds_the_deck_it_asked_for():
    import inspect
    from mace.workflow import engine
    src = inspect.getsource(engine.WorkflowEngine)
    assert '_pato.d3' in src and 'f"*_{target_calc_type.lower()}.d3"' in src


def test_the_runs_material_id_is_the_parents():
    from mace.core.identity import material_id_from_file
    from mace.database.materials import create_material_id_from_file
    assert material_id_from_file("diamond_xfac_pato.out") == create_material_id_from_file("diamond_xfac_pato.out") \
        == "diamond"
