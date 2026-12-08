"""U-413 and ac's verdict phrase: the small texts of the small commands (UXR2-ad rows 3 and 16).

- ``mace transform --atoms 1``: "moved atom 1 by (0, 0, 0.5) Å" (1.1.6: "moved them by").
- ``mace supercell``: "dia222.cif: 64 atoms (2 × 2 × 2, 3D)" (1.1.6: "(2x2x2, CRYSTAL)"); the default file name
  keeps its label (``dia_2x2x2.cif``), which MCP's ``structure_vacuum`` reads its repeats from.
- ``mace preflight --static-only``: the phrase "structural check only: CRYSTAL was not run" once (three times in
  1.1.6, with " - "), then "1 deck checked: 1 structure-only"; "structure-only" and the form "N passed" stay, as
  the GUI's preflight reads them. The same phrase is MCP ``deck_preflight``'s verdict for ``static_only``.
- ``mace completion``: one capitalization for every code ("Geometry optimization (OPT)", "Single point energy
  (SP)"), and "Total files scanned" in every code's block, each counting its own files.

Every case runs ``mace_cli`` as a subprocess (MCP: the real server over stdio) on the example suite's files.
"""
import shutil
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond"
PHRASE = "structural check only: CRYSTAL was not run"
RULE = "=" * 70


def _mace(tmp_path, cwd, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd),
                          env=mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester", COLUMNS="80"),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


@pytest.fixture
def work(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    shutil.copy(DIAMOND / "OPT" / "diamond_opt.cif", d / "dia.cif")
    shutil.copy(DIAMOND / "OPT" / "diamond_opt.d12", d / "dia.d12")
    return d


def test_transform_names_the_atom_it_moved(tmp_path, work):
    pytest.importorskip("ase")
    p = _mace(tmp_path, work, "transform", "dia.cif", "--atoms", "1", "--translate", "0", "0", "0.5", "-o", "t.cif")
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines()[0] == "dia.cif: moved atom 1 by (0, 0, 0.5) Å", p.stdout


def test_transform_counts_the_atoms_it_moved(tmp_path, work):
    pytest.importorskip("ase")
    p = _mace(tmp_path, work, "transform", "dia.cif", "--atoms", "1-3", "--translate-frac", "0.1", "0", "0",
              "-o", "t.cif")
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines()[0] == "dia.cif: moved 3 atoms by (0.1, 0, 0) of a, b, c", p.stdout


def test_supercell_says_the_repeats_and_the_dimensionality(tmp_path, work):
    pytest.importorskip("ase")
    p = _mace(tmp_path, work, "supercell", "dia.cif", "2", "2", "2", "-o", "dia222.cif")
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "dia222.cif: 64 atoms (2 × 2 × 2, 3D)", p.stdout
    q = _mace(tmp_path, work, "supercell", "dia.cif", "2", "2", "2")
    assert q.returncode == 0, q.stderr
    assert (work / "dia_2x2x2.cif").is_file()                 # the written file keeps its label
    assert q.stdout.strip() == "dia_2x2x2.cif: 64 atoms (2 × 2 × 2, 3D)", q.stdout


def test_static_preflight_says_the_phrase_once(tmp_path, work):
    p = _mace(tmp_path, work, "preflight", "--static-only", "dia.d12")
    assert p.returncode == 0, p.stdout + p.stderr
    text = p.stdout + p.stderr
    assert text.count(PHRASE) == 1, text
    assert " - CRYSTAL was not run" not in text
    assert text.strip().splitlines()[-1].endswith("1 deck checked: 1 structure-only"), text
    assert "structure-only" in text and " passed" not in text     # what the GUI's preflight reads
    assert "dia.d12" in p.stdout


def test_mcp_deck_preflight_says_the_same_phrase(tmp_path, work):
    import test_mcp_server as M
    c = M.Client(work, "--transport", "builtin")
    c.initialize()
    try:
        out = c.call("deck_preflight", {"paths": ["dia.d12"], "static_only": True})["structuredContent"]
    finally:
        assert c.close() == 0
    p = _mace(tmp_path, work, "preflight", "--static-only", "dia.d12")
    assert out["exit_code"] == 0, out
    assert out["verdict"] == PHRASE
    assert PHRASE in p.stdout and PHRASE in out["report"]


def _mixed(folder):
    folder.mkdir()
    shutil.copy(DIAMOND / "CHARGE+POTENTIAL" / "diamond_charge+potential.out", folder / "dia_cp.out")
    for f in (SUITE / "qe" / "2-dense-3d" / "diamond" / "SP").iterdir():
        if f.suffix in (".pwi", ".pwo"):
            shutil.copy(f, folder / f.name)
    for f in (SUITE / "lammps" / "2-dense-3d" / "diamond" / "SP").iterdir():
        if f.suffix in (".lmp", ".log"):
            shutil.copy(f, folder / f.name)
    return folder


def _block(out, title):
    lines = out.split("\n")
    i = lines.index(title)
    return lines[i - 1:i + 3]


def test_completion_blocks_are_written_alike(tmp_path):
    _mixed(tmp_path / "work")
    p = _mace(tmp_path, tmp_path, "completion", "-d", "work")
    assert p.returncode == 0, p.stderr
    out = p.stdout
    assert _block(out, "CRYSTAL calculations") == [RULE, "CRYSTAL calculations", RULE, "Total files scanned: 1"]
    assert _block(out, "Quantum ESPRESSO (.pwo)") == [RULE, "Quantum ESPRESSO (.pwo)", RULE, "Total files scanned: 1"]
    assert _block(out, "LAMMPS (.log)") == [RULE, "LAMMPS (.log)", RULE, "Total files scanned: 1"]
    assert "  └─ Single point energy (SP): 1" in out.split("\n")
    assert "Single Point Energy" not in out


def test_completion_titles_are_sentence_case():
    from mace.codes import outputs
    from mace.codes.crystal import classify
    assert classify.COMPLETED_BUCKET_DESCRIPTIONS["complete"] == "Geometry optimization (OPT)"
    assert classify.COMPLETED_BUCKET_DESCRIPTIONS["completesp"] == "Single point energy (SP)"
    assert outputs._kind_title("OPT") == "Geometry optimization (OPT)"
    assert outputs._kind_title("SP") == "Single point energy (SP)"
    assert outputs._kind_title("MD") == "Molecular dynamics (MD)"
    # words in brackets and a capital inside a word are kept
    assert outputs._kind_title("XFAC").startswith("X-ray structure factors (XFAC)")
    assert outputs._kind_title("SPOLBP").startswith("Spontaneous polarization (Berry phase)")
    assert outputs._kind_title("ORBITALS").startswith("Orbitals (Molden files)")
