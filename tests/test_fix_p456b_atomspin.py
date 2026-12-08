"""FIX-P456b: the starting spins a follow-up carries can be changed or dropped (F456-128, F3-89's surface half), and a
restart that fails puts the carried spins back (F456-135, FIX-P3r B7).

The parent is the hand-off's antiferromagnetic NiO (``tests/data/handoff_structures/nio_afm.d12``: R-3m, Ni, Ni, O
listed, ``ATOMSPIN`` / ``2`` / ``1 1 2 -1``) with the start of its CRYSTAL23 output (``nio_afm_scf_start.out``), whose
"ATOMS IN THE UNIT CELL" list numbers the generated atoms: ``1 T 28 NI``, ``2 T 28 NI``, ``3 T 8 O``, ``4 F 8 O``
(lines 108-114 of that file). So the deck's atoms 1, 2, 3 own the labels 1, 2 and 3-4. CRYSTAL23 manual p. 99:
ATOMSPIN gives "atom labels and spin (1, 0, -1)" and "does not work with GUESSP"; ``mace.codes.crystal.atomspin``
says how labels follow the deck's atoms (a TESTGEOM run of the same NiO, ``handoff_structures/README.md``).

Routes: ``mace_cli opt2d12 --atomspin`` (new; at the base the switch is "unrecognized"), the config route
(``"atomspin"``: the form the workflow's follow-up step and ``--config-file`` use; at the base a map is refused),
GUI Setup (``run_setup`` with the Starting spins row's flags; at the base "--atomspin sets a new calculation's
starting spins (mace convert); mace opt2d12 takes none"), MCP ``setup_d12_preview`` with ``charged.atomspin``.
"""
import json
import pickle
import shutil
from pathlib import Path
import subprocess
import sys

import pytest

from helpers import REPO_ROOT, mace_env

MACE_CLI = REPO_ROOT / "mace_cli"
HANDOFF = REPO_ROOT / "tests" / "data" / "handoff_structures"
TIMEOUT = 300
NOT_WRITTEN = "ATOMSPIN: the parent's starting spins are not written: "


def _parent(work):
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HANDOFF / "nio_afm.d12", work / "nio.d12")
    shutil.copyfile(HANDOFF / "nio_afm_scf_start.out", work / "nio.out")
    return work


def opt2d12(work, *flags, config=None, out=True):
    args = ["--d12-file", "nio.d12"] + (["--out-file", "nio.out"] if out else [])
    if config is not None:
        (work / "cfg.json").write_text(json.dumps(config))
        args += ["--config-file", "cfg.json"]
    else:
        args += ["--non-interactive", "--calc-type", "SP"]
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d12", *args, *flags], cwd=str(work),
                       env=mace_env(work.parent), capture_output=True, text=True, timeout=TIMEOUT)
    decks = {d.name: d.read_text() for d in sorted(work.glob("*.d12")) if d.name != "nio.d12"}
    return p, p.stdout + p.stderr, decks


def atomspin_block(text):
    lines = text.splitlines()
    if "ATOMSPIN" not in lines:
        return None
    i = lines.index("ATOMSPIN")
    return lines[i:i + 3]


def _only(decks, text):
    assert len(decks) == 1, text[-3000:]
    return next(iter(decks.values()))


# ------------------------------------------------------------------ the CLI switch
@pytest.mark.parametrize("flags, record", [
    (["--atomspin", "1=1", "--atomspin", "2=1"], ["ATOMSPIN", "2", "1 1 2 1"]),       # ferromagnetic
    (["--atomspin", "Ni=-1"], ["ATOMSPIN", "2", "1 -1 2 -1"]),                         # every Ni
    (["--atomspin", "2=1,1=-1"], ["ATOMSPIN", "2", "1 -1 2 1"]),                       # the pattern turned over
    # atom 3 (O) has two copies in the cell, labels 3 and 4; the Ni keep the parent's spins
    (["--atomspin", "3=1"], ["ATOMSPIN", "4", "1 1 2 -1 3 1 4 1"]),
    # an atom's pair wins over its element's
    (["--atomspin", "Ni=1", "--atomspin", "2=-1"], ["ATOMSPIN", "2", "1 1 2 -1"]),
], ids=["fm", "element", "turned", "copies", "atom-over-element"])
def test_opt2d12_atomspin_replaces_the_parents_spins(tmp_path, flags, record):
    p, text, decks = opt2d12(_parent(tmp_path / "w"), *flags)
    assert p.returncode == 0, text[-3000:]
    child = _only(decks, text)
    assert atomspin_block(child) == record, child
    lines = child.splitlines()
    assert lines.count("ATOMSPIN") == 1 and lines[-1] == "END"
    assert lines.index("ATOMSPIN") < max(i for i, x in enumerate(lines) if x == "END")
    assert "ATOMSPIN: the starting spins asked for are written" in text, text[-3000:]


def test_opt2d12_atomspin_none_drops_them(tmp_path):
    p, text, decks = opt2d12(_parent(tmp_path / "w"), "--atomspin", "none")
    assert p.returncode == 0, text[-3000:]
    assert atomspin_block(_only(decks, text)) is None
    assert NOT_WRITTEN + "atomspin none was chosen" in text, text[-3000:]


def test_guard_without_the_switch_the_child_carries_the_parents_record(tmp_path):
    """Green at the base and the head: FP3-atomspin-follow-up as it was."""
    p, text, decks = opt2d12(_parent(tmp_path / "w"))
    assert p.returncode == 0, text[-3000:]
    assert atomspin_block(_only(decks, text)) == ["ATOMSPIN", "2", "1 1 2 -1"]
    assert "ATOMSPIN: the parent's starting spins are kept" in text


@pytest.mark.parametrize("flags, rc, line", [
    (["--atomspin", "5=1"], 1, "atom 5 is not in the deck, which lists 3 atoms"),
    (["--atomspin", "Fe=1"], 1, "the deck has no Fe atom (its elements: Ni, O)"),
    (["--atomspin", "Ni1=1"], 2, "'atomspin' in a follow-up takes N=spin (N: the atom's number in the deck's atom "
                                 "list) or Element=spin pairs with spin 1, 0 or -1, or none, not 'Ni1=1'"),
    (["--atomspin", "1=2"], 2, "not '1=2'"),
], ids=["no-such-atom", "no-such-element", "a-cif-label", "a-spin-of-2"])
def test_opt2d12_atomspin_it_cannot_place_is_refused_and_nothing_is_written(tmp_path, flags, rc, line):
    p, text, decks = opt2d12(_parent(tmp_path / "w"), *flags)
    assert p.returncode == rc and not decks, text[-3000:]
    assert line in text, text[-3000:]
    assert "Traceback" not in text


def test_opt2d12_atomspin_without_the_parents_output_is_refused(tmp_path):
    """The deck alone does not number the generated atoms: the parent's output is needed, and nothing is written."""
    p, text, decks = opt2d12(_parent(tmp_path / "w"), "--atomspin", "1=1", out=False)
    assert p.returncode == 1 and not decks, text[-3000:]
    assert "the deck's atoms are numbered from the parent output's atom list" in text, text[-3000:]


# ------------------------------------------------------------------ the config route (the workflow's follow-up step)
def test_the_config_route_takes_a_map(tmp_path):
    p, text, decks = opt2d12(_parent(tmp_path / "w"), config={"calculation_type": "SP", "atomspin": {"1": 1, "2": 1}})
    assert p.returncode == 0, text[-3000:]
    assert atomspin_block(_only(decks, text)) == ["ATOMSPIN", "2", "1 1 2 1"]
    # the CLI switch writes the same deck
    q, text2, decks2 = opt2d12(_parent(tmp_path / "v"), "--atomspin", "1=1,2=1",
                               config={"calculation_type": "SP"})
    assert q.returncode == 0 and list(decks2.values()) == list(decks.values()), text2[-3000:]


def test_the_config_routes_site_label_map_is_refused(tmp_path):
    p, text, decks = opt2d12(_parent(tmp_path / "w"),
                             config={"calculation_type": "SP", "atomspin": {"Ni1": -1, "Ni2": 1}})
    assert p.returncode == 1 and not decks, text[-3000:]
    assert "not 'Ni1=-1'" in text, text[-3000:]


# ------------------------------------------------------------------ GUI Setup and MCP
def test_gui_setup_row_and_sites_for_a_follow_up(tmp_path):
    from mace.gui import setup as S
    row = next(r for r in S.charge_schema() if r["id"] == "atomspin")
    assert row["modes"] == ["cif2d12", "opt2d12"]
    assert S.flag_args(S.charge_flags({"atomspin": {"1": 1, "2": 1}}), "opt2d12") == \
        ["--atomspin", "1=1", "--atomspin", "2=1"]
    work = _parent(tmp_path / "p")
    cache = {}

    def run(flags, tag):
        return S.run_setup(S.Request({"answers": {}, "preview": True, "flags": flags}), "opt2d12", "SP",
                           tmp_path / f"w_{tag}", work / "nio.out", "nio.out", ("t", "SP", tag),
                           lambda k: cache.get(pickle.dumps(k)), lambda k, v, n: cache.__setitem__(pickle.dumps(k), v))

    r = run({}, "0")
    assert atomspin_block(r["deck"]) == ["ATOMSPIN", "2", "1 1 2 -1"], r["deck"]
    # the row's sites for a follow-up: the deck's atoms by number, with the parent's carried spins (the "Not set"
    # text), from Setup's run as a new calculation's CIF site labels are; each carried spin names where it comes from
    # (RF456-R3-N4: a follow-up's Starting spins rows say "from the parent deck")
    p = "the parent deck"
    assert r["site_labels"] == [{"label": "1", "element": "Ni", "spin": 1, "from": p},
                                {"label": "2", "element": "Ni", "spin": -1, "from": p},
                                {"label": "3", "element": "O", "spin": 0, "from": p}]
    r = run({"atomspin": {"1": 1, "2": 1}}, "1")
    assert not r.get("error"), r
    assert atomspin_block(r["deck"]) == ["ATOMSPIN", "2", "1 1 2 1"], r["deck"]
    r = run({"atomspin": "none"}, "2")
    assert atomspin_block(r["deck"]) is None, r["deck"]


def test_mcp_setup_d12_preview_of_a_follow_up_takes_the_switch(tmp_path):
    from test_mcp_codes import Client, _base_env
    root = _parent(tmp_path / "root")
    c = Client(root, "--transport", "builtin", env=_base_env(tmp_path))
    c.initialize()
    try:
        r = c.call("setup_d12_preview", {"structure": "nio.out", "options": {"calculation_type": "SP"},
                                         "charged": {"atomspin": {"1": 1, "2": 1}}})
        assert not r["isError"], r["content"][0]["text"]
        (deck,) = r["structuredContent"]["decks"]
        assert atomspin_block(deck["text"]) == ["ATOMSPIN", "2", "1 1 2 1"], deck["text"]
        r = c.call("setup_d12_preview", {"structure": "nio.out", "options": {"calculation_type": "SP"},
                                         "charged": {"atomspin": {"7": 1}}})
        assert r["isError"] and "atom 7 is not in the deck, which lists 3 atoms" in r["content"][0]["text"], r
    finally:
        assert c.close() == 0


# ------------------------------------------------------------------ B7: a restart that raises puts the spins back
def test_a_restart_that_raises_leaves_the_carried_spins_in_the_deck(tmp_path, monkeypatch):
    """FIX-P3r B7: the carried ATOMSPIN is taken out before the GUESSP restart is checked; when that check raises
    (here: the staging copy fails), the deck is left with its spins, not without both ATOMSPIN and GUESSP."""
    from mace.codes.crystal.d12 import CRYSTALOptToD12 as M
    work = _parent(tmp_path / "w")
    (work / "nio.f9").write_bytes(b"\0" * 64)
    (work / "cfg.json").write_text(json.dumps({"calculation_type": "SP", "guessp_restart": True}))

    def boom(*a, **k):
        raise OSError("the disk is full")

    monkeypatch.setattr(M, "guessp_restart", boom)
    monkeypatch.chdir(work)
    with pytest.raises(OSError):
        M.process_files(str(work / "nio.out"), str(work / "nio.d12"), config_file=str(work / "cfg.json"),
                        confirm_config=False, unattended=True)
    (child,) = [d for d in work.glob("*.d12") if d.name != "nio.d12"]
    assert atomspin_block(child.read_text()) == ["ATOMSPIN", "2", "1 1 2 -1"]
    assert "GUESSP" not in [x.strip() for x in child.read_text().splitlines()]


def test_the_workflow_restart_that_raises_leaves_the_carried_spins_in_the_deck(tmp_path):
    """FIX-P3r B7, the engine's half: the engine takes the carried ATOMSPIN out before its GUESSP restart; when the
    restart raises, the deck keeps its spins (it was left with neither ATOMSPIN nor GUESSP)."""
    from test_fix_p3b_workflow_atomspin import ATOMSPIN, CHILD, PARENT
    from test_guessp_engine_chain import _engine, _fake_opt2d12
    eng = _engine(tmp_path, source_deck=PARENT, execution_settings={"guessp_restart": True})

    seen = []
    real = eng._restart

    def boom(kind, *args):
        if kind != "guessp":                    # the engine's other restarts (a 2c guess's move) run as they do
            return real(kind, *args)
        deck = next(Path(a) for a in args if str(a).endswith(".d12") and "step_" in str(a))
        seen.append((deck, deck.read_text()))
        raise OSError("the disk is full")

    eng._restart = boom
    _fake_opt2d12(eng, CHILD)
    try:
        eng.generate_numbered_calculation("c1", "SP")
    except OSError:
        pass                                    # raised, or caught by the engine's own handler: the deck is the test
    ((deck, during),) = seen
    assert ATOMSPIN not in during               # taken out for the restart
    assert deck.read_text() == CHILD            # and put back when the restart raised


def test_a_folder_run_reads_each_cif_once_for_its_starting_spins(monkeypatch, tmp_path):
    """FIX-P3r B11: ``--atomspin``'s check of a folder's CIFs and the spins' own cell read each CIF once."""
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE (absent in CI)")
    pytest.importorskip("spglib", reason="the starting spins' cell is found with spglib")
    from mace.codes import cli
    from mace.codes.crystal.d12 import NewCifToD12 as N
    cif = tmp_path / "NiO_afm.cif"
    shutil.copyfile(REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm.cif", cif)
    reads = []
    real = cli._read_cif

    def counted(path):
        reads.append(str(path))
        return real(path)

    monkeypatch.setattr(cli, "_read_cif", counted)
    options = {"atomspin": {"Ni1": 1, "Ni2": -1}, "dimensionality": "CRYSTAL"}
    N._check_atomspin_sites([str(cif)], options)
    (tmp_path / "spin").mkdir()
    cell = N._spin_cell(str(cif), options, str(tmp_path / "spin"))
    assert cell is not None and cell.atomspin
    assert reads == [str(cif)], reads
