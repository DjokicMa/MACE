"""Calculation Setup stages for `mace opt2d3` only the deck and the wavefunction the command reads: the output's own
(NAMES-d1a rows 4 and 5; Upgrading sentence S-67).

Before: `_d12_globs` gave every `<name>*.d12` and `<first stem token>*.d12` beside the output, so the preview of
`NiO.out` copied `NiO2.d12` (another material) and the deck took its SHRINK, as the command did. Now Setup asks the
command's own rule (`d3_kpoints.own_decks`): `NiO.d12`, or the material name with a calculation word (`NiO_opt.d12`).
A bare `fort.9` or `fort.98` was offered whatever ran in the folder; now only beside one output, as the command.
"""
import sys

import pytest

import guiharness as H

pytest.importorskip("numpy")

sys.path.insert(0, str(H.REPO_ROOT))
from mace.gui import setup as S  # noqa: E402

OUT = H.EXAMPLES / "outputs" / "Si_sp.out"
DECK = H.EXAMPLES / "outputs" / "Si_sp.d12"


def folder(path, decks):
    path.mkdir()
    (path / "NiO.out").write_bytes(OUT.read_bytes())
    for name in decks:
        (path / name).write_bytes(DECK.read_bytes())
    return path


def test_setup_stages_no_neighbor_deck(tmp_path):
    d = folder(tmp_path / "d", ["NiO2.d12", "NiO_opt.d12", "1_NiO.d12"])
    assert [p.name for p in S._d12_globs(d / "NiO.out")] == ["NiO_opt.d12"]
    st = S.stage("opt2d3", "BAND", tmp_path / "work", d / "NiO.out", "NiO.out")
    staged = sorted(p.name for p in st.tree.iterdir())
    assert "NiO2.d12" not in staged and "1_NiO.d12" not in staged and "NiO_opt.d12" in staged, staged


def test_setup_stages_the_outputs_own_deck_first(tmp_path):
    d = folder(tmp_path / "d", ["NiO.d12", "NiO_opt.d12"])
    assert [p.name for p in S._d12_globs(d / "NiO.out")] == ["NiO.d12"]


def test_the_first_token_of_a_stem_chooses_no_deck(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    (d / "1_dia_sp.out").write_bytes(OUT.read_bytes())
    (d / "1_other.d12").write_bytes(DECK.read_bytes())
    assert S._d12_globs(d / "1_dia_sp.out") == []


def test_setup_takes_a_bare_fort9_only_beside_one_output(tmp_path):
    # row 5 (S-67's second clause): the command's rule, d3_kpoints.other_outputs
    two = tmp_path / "two"
    two.mkdir()
    for name in ("NiO_sp.out", "Other_sp.out"):
        (two / name).write_bytes(OUT.read_bytes())
    (two / "fort.9").write_text("x")
    assert S.find_wavefunction(two / "NiO_sp.out") is None
    st = S.stage("opt2d3", "BAND", tmp_path / "work", two / "NiO_sp.out", "NiO_sp.out")
    assert not (st.tree / "fort.9").exists()
    one = tmp_path / "one"
    one.mkdir()
    (one / "NiO_sp.out").write_bytes(OUT.read_bytes())
    (one / "slurm-12345.out").write_text("a job's log\n")
    (one / "fort.98").write_text("x")
    assert S.find_wavefunction(one / "NiO_sp.out")["name"] == "fort.98"
