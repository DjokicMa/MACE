"""CRYSTAL's starting spins (ATOMSPIN) from CIF site labels and magnetic CIFs: "q5 yes" (Marcus Djokic, 2026-11-14),
confirming that "CRYSTAL Setup and `mace convert` read per-site spins, write the moment-allowed symmetry and ATOMSPIN,
one HPCC CRYSTAL NiO AFM run".

Every case runs ``mace_cli convert --batch`` as a subprocess on a folder of its own, with the options of
``handoff_in.options_for`` for an SP with MACE's CRYSTAL default (HSE06-D3, POB-TZVP-REV2, spin-polarized), so a
deck from the CIF route can be compared with the one the hand-off from another code writes (one code path,
``handoff_in.spin_cell`` and ``with_atomspin``).

9.  ``tests/data/mcif/NiO_afm.cif`` (R-3m; sites Ni1, Ni2, O1) with ``--atomspin Ni1=1 --atomspin Ni2=-1``: the deck
    keeps R-3m (166) and carries ``ATOMSPIN`` / ``2`` / ``1 1 2 -1`` before its last END (the numbering CRYSTAL23
    printed for this cell: ``tests/data/handoff_structures/nio_afm_testgeom.out``, "1 T 28 NI", "2 T 28 NI");
    comma-joined pairs write the same bytes; equal spins give Fm-3m (225) and one Ni; the refusals; the deck equals,
    apart from its title line, ``handoff_in.write_deck``'s from the same structure with moments ±1.9 μB.
10. ``NiO_afm_R-3m.mcif`` and ``NiO_afm_P1.mcif`` with no switch: test 9's deck apart from its title line;
    ``--atomspin none``: no ATOMSPIN, Fm-3m; the bad files: their reasons, exit 2.
11. The deck of an ``.mcif`` is named without ``.mcif``; a folder with a ``.cif`` and an ``.mcif`` writes two decks.
12. Nothing else moves: the suite's CIFs without a switch write the decks they wrote before (golden item 2 holds the
    corpus); spin off: no ATOMSPIN, with the note; a 2D structure with spins is written in P1.
13. MCP ``setup_d12_preview`` with ``charged.atomspin`` and on an ``.mcif``: the CLI's decks; a bad key: the CLI's
    text.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = REPO_ROOT / "tests" / "data" / "mcif"
NIO = DATA / "NiO_afm.cif"
R3M = DATA / "NiO_afm_R-3m.mcif"
P1 = DATA / "NiO_afm_P1.mcif"
SUITE = REPO_ROOT / "examples" / "suite"
HBN = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
DECK_NAME = "_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12"
TIMEOUT = 300


def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the starting spins' symmetry comes from spglib")


def _options(tmp_path, dimensionality="CRYSTAL", **extra):
    """The hand-off's own options for an SP (``handoff_in.options_for``), as an options file."""
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.d12.basis_library import portable_options
    from mace.core.calculation import CalculationSpec
    from mace.methods import dft
    calc = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    options = handoff_in.options_for(calc, dimensionality)
    options.update(extra)
    path = tmp_path / ("opts-%s-%d.json" % (dimensionality, len(list(tmp_path.glob("opts-*.json")))))
    path.write_text(json.dumps(portable_options(options), indent=2))
    return path


def convert(tmp_path, files, *flags, name="run", options=None):
    """``mace convert --batch --cif-dir <folder> --options-file <opts> <flags>`` on copies of ``files``:
    (process, folder, {deck name: text})."""
    _ase()
    work = tmp_path / name
    work.mkdir()
    for f in files:
        if isinstance(f, tuple):
            (work / f[0]).write_text(f[1], encoding="utf-8")
        else:
            shutil.copyfile(f, work / Path(f).name)
    env = mace_env(tmp_path, USER="tester")
    env.pop("PYTHONPATH", None)
    site = tmp_path / "site.toml"
    site.write_text("")
    env["MACE_SITE_CONFIG"] = str(site)
    opts = options or _options(tmp_path)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--batch", "--cif-dir", str(work),
                        "--options-file", str(opts), *flags], cwd=str(work), env=env, capture_output=True, text=True,
                       timeout=TIMEOUT)
    return p, work, {d.name: d.read_text() for d in sorted(work.glob("*.d12"))}


def atomspin(text):
    lines = text.splitlines()
    if "ATOMSPIN" not in lines:
        return None
    i = lines.index("ATOMSPIN")
    return lines[i + 1:i + 3]


def group(text):
    return int(text.splitlines()[3].split()[0])


def body(text):
    return text.splitlines()[1:]


def ok(p):
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def refused(p, decks, text):
    assert p.returncode == 2 and text in p.stdout + p.stderr, p.stdout + p.stderr
    assert not decks, decks


# --- 9. site labels -------------------------------------------------------------------------------------------------

def test_site_spins_keep_the_afm_group_and_write_atomspin(tmp_path):
    p, work, decks = convert(tmp_path, [NIO], "--atomspin", "Ni1=1", "--atomspin", "Ni2=-1")
    ok(p)
    (text,) = decks.values()
    assert list(decks) == ["NiO_afm" + DECK_NAME]
    assert group(text) == 166 and atomspin(text) == ["2", "1 1 2 -1"], text
    lines = text.splitlines()
    assert lines.index("ATOMSPIN") < max(i for i, x in enumerate(lines) if x == "END") and "SPIN" in lines
    assert ("the deck uses R-3m (166), the group that keeps the starting spins; without them the CIF is Fm-3m (225)"
            in p.stdout + p.stderr)
    p2, _, comma = convert(tmp_path, [NIO], "--atomspin", "Ni1=1,Ni2=-1", name="comma")
    assert ok(p2) and list(comma.values()) == [text]
    p3, _, fm = convert(tmp_path, [NIO], "--atomspin", "Ni1=1", "--atomspin", "Ni2=1", name="fm")
    (ftext,) = fm.values()
    assert ok(p3) and group(ftext) == 225 and atomspin(ftext) == ["1", "1 1"], ftext


def test_the_cif_route_is_the_handoffs_path(tmp_path):
    """The deck of test 9 equals, apart from its title line, the one ``handoff_in.write_deck`` writes for the same
    structure with moments +1.9 / -1.9 μB on the two Ni sites (the cross-code hand-off's moment-typed symmetry)."""
    _ase()
    import dataclasses
    from mace.codes import cli
    from mace.codes.crystal import handoff_in
    from mace.core.calculation import CalculationSpec
    from mace.core.structure import Structure
    from mace.methods import dft
    p, _, decks = convert(tmp_path, [NIO], "--atomspin", "Ni1=1", "--atomspin", "Ni2=-1")
    (text,) = decks.values()
    s = Structure.from_ase(cli._read_cif(NIO), pbc=(True, True, True))
    s = dataclasses.replace(s, magmoms=tuple(1.9 if lab == "Ni1" else -1.9 if lab == "Ni2" else 0.0 for lab in s.labels))
    calc = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal", settings={})
    deck = handoff_in.write_deck(calc, s, tmp_path / "handoff", "job")
    assert body(deck.read_text()) == body(text)


def test_the_site_refusals_name_the_structures_sites(tmp_path):
    p, _, decks = convert(tmp_path, [NIO], "--atomspin", "Ni3=1", name="a")
    refused(p, decks, "'atomspin': the structure has no site Ni3 (its sites: Ni1, Ni2, O1)")
    p, _, decks = convert(tmp_path, [NIO], "--atomspin", "Ni=1", "--atomspin", "Ni1=1", name="b")
    refused(p, decks, "'atomspin' names Ni and its site Ni1: give one or the other")
    plain = ("NiO_plain.cif", "data_NiO\n_cell_length_a 4.17\n_cell_length_b 4.17\n_cell_length_c 4.17\n"
             "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n_space_group_IT_number 225\n"
             "_space_group_name_H-M_alt 'F m -3 m'\nloop_\n_atom_site_type_symbol\n_atom_site_fract_x\n"
             "_atom_site_fract_y\n_atom_site_fract_z\nNi 0 0 0\nO 0.5 0.5 0.5\n")
    p, _, decks = convert(tmp_path, [plain], "--atomspin", "Ni1=1", name="c")
    refused(p, decks, "'atomspin': this structure has no site labels (a CIF's _atom_site_label gives them)")
    p, _, decks = convert(tmp_path, [NIO], "--atomspin", "Ni1=2", name="d")
    refused(p, decks, "'atomspin' takes 1 (alpha), -1 (beta) or 0 per site, not '2'")


# --- 10. magnetic CIFs ----------------------------------------------------------------------------------------------

def test_a_magnetic_cif_writes_its_spins_with_no_switch(tmp_path):
    _, _, labeled = convert(tmp_path, [NIO], "--atomspin", "Ni1=1", "--atomspin", "Ni2=-1", name="labels")
    (want,) = labeled.values()
    for src in (R3M, P1):
        p, _, decks = convert(tmp_path, [src], name=src.stem)
        ok(p)
        (text,) = decks.values()
        assert atomspin(text) == ["2", "1 1 2 -1"] and group(text) == 166, text
        if src == R3M:
            assert body(text) == body(want)
    p, _, decks = convert(tmp_path, [R3M], "--atomspin", "none", name="none")
    (text,) = decks.values()
    assert ok(p) and atomspin(text) is None and group(text) == 225, text


@pytest.mark.parametrize("name,text", [("noncollinear.mcif", "its moments are not collinear"),
                                       ("incommensurate.mcif", "an incommensurate magnetic structure"),
                                       ("partial.mcif", "site O1 is partly occupied")])
def test_the_bad_magnetic_cifs_are_refused_on_the_crystal_route(tmp_path, name, text):
    p, _, decks = convert(tmp_path, [DATA / name])
    refused(p, decks, name + ": " + text)


# --- 11. names and globs --------------------------------------------------------------------------------------------

def test_names_and_globs(tmp_path):
    p, _, decks = convert(tmp_path, [NIO, R3M])
    ok(p)
    assert sorted(decks) == ["NiO_afm" + DECK_NAME, "NiO_afm_R-3m" + DECK_NAME]


# --- 12. nothing else moves -----------------------------------------------------------------------------------------

def test_a_cif_without_a_switch_writes_todays_deck(tmp_path):
    """The deck of a CIF with no switch never passes through the spin path: the same bytes with a magnetic CIF in
    the folder or not, and no ATOMSPIN; its group is the CIF's own R-3m, whose two Ni sites cif2d12 keeps apart in
    CIF symmetry mode, as before (byte equality with the base is golden item 2's)."""
    _, _, alone = convert(tmp_path, [NIO], name="alone")
    _, _, both = convert(tmp_path, [NIO, R3M], name="both")
    (text,) = alone.values()
    assert both["NiO_afm" + DECK_NAME] == text and atomspin(text) is None and group(text) == 166


def test_spin_off_writes_no_atomspin_and_says_so(tmp_path):
    opts = _options(tmp_path, is_spin_polarized=False, spin_polarized=False)
    p, _, decks = convert(tmp_path, [R3M], options=opts)
    (text,) = decks.values()
    assert ok(p) and atomspin(text) is None
    assert ("the deck is closed shell (spin off): no ATOMSPIN is written for the starting spins of "
            "NiO_afm_R-3m.mcif") in p.stdout + p.stderr


def test_a_slab_with_spins_is_written_in_p1(tmp_path):
    opts = _options(tmp_path, "SLAB")
    p, _, decks = convert(tmp_path, [HBN], "--atomspin", "B1=1", options=opts)
    ok(p)
    (text,) = decks.values()
    assert atomspin(text) == ["1", "1 1"], text
    from mace.codes.crystal import handoff_in
    note = handoff_in.ATOMSPIN_P1.format(child=handoff_in._child_label(), d=2)
    assert note in p.stdout + p.stderr and text.splitlines()[1:3] == ["SLAB", "1"], p.stdout   # layer group 1


def test_opt2d12_takes_no_atomspin(tmp_path):
    _ase()
    env = mace_env(tmp_path, USER="tester")
    env.pop("PYTHONPATH", None)
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d12", "--atomspin", "Ni1=1"],
                       cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=TIMEOUT)
    assert p.returncode == 2 and "--atomspin" in p.stderr, p.stdout + p.stderr


# --- 13. MCP and GUI Setup's switches -------------------------------------------------------------------------------

def test_setup_switch_rows_and_args():
    from mace.gui import setup
    row = next(r for r in setup.charge_schema() if r["id"] == "atomspin")
    assert (row["switch"], row["kind"], row["label"], row["modes"], row["batch"]) == \
        ("--atomspin", "site_map", "Starting spins", ["cif2d12", "opt2d12"], False)
    assert row["not_set"] == "Not set: from the structure's moments (.mcif) or a follow-up's parent, else none"
    flags = setup.charge_flags({"atomspin": {"Ni1": 1, "Ni2": -1}})
    assert setup.flag_args(flags, "cif2d12") == ["--atomspin", "Ni1=1", "--atomspin", "Ni2=-1"]
    assert setup.flag_args(setup.charge_flags({"atomspin": "none"}), "cif2d12") == ["--atomspin", "none"]
    with pytest.raises(setup.SetupError):
        setup.charge_flags({"atomspin": {"Ni1": 2}})
    # a follow-up takes them too (mace opt2d12 --atomspin, F456-128)
    assert setup.flag_args(flags, "opt2d12") == ["--atomspin", "Ni1=1", "--atomspin", "Ni2=-1"]
    with pytest.raises(setup.SetupError):
        setup.charge_flags({"atomspin": {"Ni1": 1}}, setup.BATCH_CHARGE_FLAGS)
    assert setup.mode_for("x.mcif") == "cif2d12"


def test_run_setups_site_labels():
    _ase()
    from mace.gui import setup
    assert setup.site_labels_of(NIO) == [{"label": "Ni1", "element": "Ni"}, {"label": "Ni2", "element": "Ni"},
                                         {"label": "O1", "element": "O"}]
    assert setup.site_labels_of(R3M) == [{"label": "Ni1", "element": "Ni", "spin": 1},
                                         {"label": "Ni2", "element": "Ni", "spin": -1},
                                         {"label": "O1", "element": "O", "spin": 0}]


def test_mcp_setup_d12_preview_takes_the_switch_and_the_mcif(tmp_path):
    _ase()
    from test_mcp_codes import Client, _base_env
    root = tmp_path / "root"
    root.mkdir()
    for f in (NIO, R3M):
        shutil.copyfile(f, root / f.name)
    _, _, labeled = convert(tmp_path, [NIO], "--atomspin", "Ni1=1", "--atomspin", "Ni2=-1", name="cli")
    options = json.loads(_options(tmp_path).read_text())
    c = Client(root, "--transport", "builtin", env=_base_env(tmp_path))
    c.initialize()
    try:
        r = c.call("setup_d12_preview", {"structure": NIO.name, "options": options,
                                         "charged": {"atomspin": {"Ni1": 1, "Ni2": -1}}})
        assert not r["isError"], r["content"][0]["text"]
        (deck,) = r["structuredContent"]["decks"]
        assert body(deck["text"]) == body(list(labeled.values())[0])
        r = c.call("setup_d12_preview", {"structure": R3M.name, "options": options})
        assert not r["isError"], r["content"][0]["text"]
        (deck,) = r["structuredContent"]["decks"]
        assert atomspin(deck["text"]) == ["2", "1 1 2 -1"] and deck["name"] == "NiO_afm_R-3m" + DECK_NAME
        r = c.call("setup_d12_preview", {"structure": NIO.name, "options": options, "charged": {"atomspin": {"Ni3": 1}}})
        assert r["isError"] and "'atomspin': the structure has no site Ni3" in r["content"][0]["text"], r
    finally:
        assert c.close() == 0


def test_the_committed_decks_are_the_clis(tmp_path):
    """tests/data/crystal_mag: the decks CRYSTAL23 ran (its README) are the ones mace convert writes today."""
    committed = REPO_ROOT / "tests" / "data" / "crystal_mag"
    for test, flags in (("cry_nio_afm", ("--atomspin", "Ni1=1", "--atomspin", "Ni2=-1")),
                        ("cry_nio_fm", ("--atomspin", "Ni1=1", "--atomspin", "Ni2=1"))):
        name = "m117qm_%s.cif" % test
        p, _, decks = convert(tmp_path, [(name, NIO.read_text())], *flags, name=test)
        ok(p)
        (deck,) = decks
        assert decks[deck] == (committed / deck).read_text(), deck
