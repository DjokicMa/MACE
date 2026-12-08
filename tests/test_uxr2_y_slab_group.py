"""`mace convert` writes a slab CIF in the layer group its space group maps to when the atoms are on that group's
origin, and otherwise in layer group 1 (U-337; Upgrading sentence S-18).

Before: choosing 2D for the example suite's hBN (space group 187, layer group 78, a group whose mirror fixes z)
stopped with "Aborting D12 file creation: space group 187 maps to SLAB group 78 ... Set options['layer_group']
explicitly ...", and no deck, on the questions and with --batch alike.

Now: the slab is compared with the group as CRYSTAL reads it. hBN, with its layer on z = 0, is written in layer group
78; its geometry block is the one of the suite's own deck (examples/suite/3-slab-2d/hBN/OPT/hBN_opt.d12, written by
hand from the same CIF with layer_group 78 named). A copy whose layer sits on z = 0.1 (its own operators, so the file
still describes one layer) or whose atoms are moved in the plane is the group off its origin: --batch writes it in
layer group 1 with one line, and the custom path of the questions asks "Write it in layer group 1 (every atom)?".
The group 1 deck is the one `--layer-group 1` writes. `mace convert` takes --layer-group N and --rod-group N, and no
refusal of the group step names an options key.

Every run is `mace_cli convert` as a subprocess. The expected geometry comes from the suite's committed deck, the
operators of P -6 m 2 from the International Tables (group 187), never from the code under test.
"""
import json
import re
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env, run_mace

pytest.importorskip("ase")
pytest.importorskip("spglib")

SUITE = REPO_ROOT / "examples" / "suite"
HBN = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
HBN_DECK = SUITE / "3-slab-2d" / "hBN" / "OPT" / "hBN_opt.d12"
DIAMOND = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
# the custom path to a SLAB OPT deck: no to the defaults, Enter to the symmetry settings, 2 (2D), then the
# 14 remaining setup questions with Enter
CUSTOM_2D = "n\n\n2\n" + "\n" * 14
NOTE = ("Note: hBN_shift_SLAB_OPT_symm_PBE-D3_POB-DZVP-REV2.d12: written in layer group 1 (its atoms are off "
        "layer group 78's origin); --layer-group N sets the group.")
QUESTION = "Write it in layer group 1 (every atom)? [Y/n]"
OPTIONS = {"dimensionality": "SLAB", "calculation_type": "OPT", "optimization_type": "ATOMONLY", "method": "DFT",
           "functional": "PBE", "dispersion": True, "basis_set": "POB-DZVP-REV2", "basis_set_type": "INTERNAL",
           "dft_grid": "LGRID", "use_smearing": True, "smearing_width": 0.01}

# P -6 m 2 (International Tables, group 187): the rows of each rotation over (x, y, z)
P6M2 = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((0, -1, 0), (1, -1, 0), (0, 0, 1)), ((-1, 1, 0), (-1, 0, 0), (0, 0, 1)),
        ((1, 0, 0), (0, 1, 0), (0, 0, -1)), ((0, -1, 0), (1, -1, 0), (0, 0, -1)), ((-1, 1, 0), (-1, 0, 0), (0, 0, -1)),
        ((0, -1, 0), (-1, 0, 0), (0, 0, 1)), ((-1, 1, 0), (0, 1, 0), (0, 0, 1)), ((1, 0, 0), (1, -1, 0), (0, 0, 1)),
        ((0, -1, 0), (-1, 0, 0), (0, 0, -1)), ((-1, 1, 0), (0, 1, 0), (0, 0, -1)), ((1, 0, 0), (1, -1, 0), (0, 0, -1))]


def _op(rows, tenths):
    """'x,y,z' text of the rotation ``rows`` with the translation ``tenths`` (in tenths of the axes)."""
    out = []
    for row, t in zip(rows, tenths):
        text = "".join(("+" if c > 0 else "-") + ("" if abs(c) == 1 else str(abs(c))) + v
                       for c, v in zip(row, "xyz") if c)
        t %= 10
        out.append(text.lstrip("+") + (f"+{t}/10" if t else ""))
    return ",".join(out)


def shifted_hbn(dx, dz):
    """The suite's hBN layer moved by (dx, dx, dz) tenths of the axes, with P -6 m 2's operators about the moved
    origin (x' = R(x - p) + p): the same single layer, off layer group 78's origin as CRYSTAL reads it."""
    p = (dx, dx, dz)
    ops = []
    for rows in P6M2:
        rp = [sum(c * v for c, v in zip(row, p)) for row in rows]
        ops.append(_op(rows, [a - b for a, b in zip(p, rp)]))
    text = HBN.read_text(encoding="utf-8")
    head, atoms = text.split("loop_\n", 1)
    loop = "loop_\n_symmetry_equiv_pos_as_xyz\n" + "".join(f"'{o}'\n" for o in ops) + "\n"
    atoms = atoms.replace("B1 B 0.3333333333 0.6666666667 0.0000000000",
                          "B1 B %.10f %.10f %.10f" % (1 / 3 + dx / 10, 2 / 3 + dx / 10, dz / 10))
    atoms = atoms.replace("N1 N 0.6666666667 0.3333333333 0.0000000000",
                          "N1 N %.10f %.10f %.10f" % (2 / 3 + dx / 10, 1 / 3 + dx / 10, dz / 10))
    return head + loop + "loop_\n" + atoms


def geometry(deck_text):
    """The deck's structure block: SLAB, the group, the cell line, the atom count and the atom records."""
    lines = deck_text.splitlines()
    i = lines.index("SLAB")
    n = int(lines[i + 3])
    return lines[i:i + 4 + n]


def convert(tmp_path, name, cif_text, *flags, stdin=None, options=True):
    folder = tmp_path / name
    folder.mkdir()
    stem = "hBN" if name.startswith("hbn") else "hBN_shift"
    (folder / f"{stem}.cif").write_text(cif_text, encoding="utf-8")
    args = ["convert", "--cif-dir", "."]
    if options:
        (folder / "options.json").write_text(json.dumps(OPTIONS), encoding="utf-8")
        args += ["--batch", "--options-file", "options.json"]
    proc = run_mace(*args, *flags, cwd=folder, env=mace_env(tmp_path / f"env-{name}", MACE_FOLDER_SETTINGS="none"),
                    stdin=stdin)
    decks = sorted(folder.glob("*.d12"))
    return proc, proc.stdout + proc.stderr, decks


def test_hbn_answered_2d_on_the_questions_is_written_in_layer_group_78(tmp_path):
    proc, out, decks = convert(tmp_path, "hbn-custom", HBN.read_text(encoding="utf-8"),
                               stdin=CUSTOM_2D + "\n" * 20, options=False)
    assert proc.returncode == 0 and len(decks) == 1, out
    assert geometry(decks[0].read_text()) == geometry(HBN_DECK.read_text()), out
    assert "options[" not in out and QUESTION not in out


def test_hbn_with_batch_is_written_in_layer_group_78(tmp_path):
    proc, out, decks = convert(tmp_path, "hbn-batch", HBN.read_text(encoding="utf-8"))
    assert proc.returncode == 0 and len(decks) == 1, out
    assert geometry(decks[0].read_text()) == geometry(HBN_DECK.read_text()), out
    assert "SLAB group 78 from space group 187 (manual Appendix A.2)" in out


@pytest.mark.parametrize("dx, dz", [(0, 1), (1, 0)], ids=["layer-on-z-0.1", "moved-in-the-plane"])
def test_a_slab_off_the_groups_origin_is_written_in_layer_group_1_with_a_note(tmp_path, dx, dz):
    text = shifted_hbn(dx, dz)
    proc, out, decks = convert(tmp_path, f"shift-{dx}{dz}", text)
    assert proc.returncode == 0 and len(decks) == 1, out
    deck = decks[0].read_text()
    assert NOTE in out.replace("\n", " ") or NOTE in out, out
    assert geometry(deck)[:2] == ["SLAB", "1"] and geometry(deck)[3] == "2", deck
    # the deck --layer-group 1 writes for the same file
    proc1, out1, decks1 = convert(tmp_path, f"shift-{dx}{dz}-g1", text, "--layer-group", "1")
    assert proc1.returncode == 0 and len(decks1) == 1, out1
    assert deck == decks1[0].read_text()
    assert "options[" not in out


def test_the_custom_path_asks_and_enter_writes_layer_group_1(tmp_path):
    text = shifted_hbn(0, 1)
    proc, out, decks = convert(tmp_path, "shift-ask", text, stdin=CUSTOM_2D + "\n" * 20, options=False)
    assert proc.returncode == 0 and len(decks) == 1, out
    assert QUESTION in out, out
    assert "hBN_shift_SLAB_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12: its atoms are off layer group 78's origin as " \
           "CRYSTAL reads it." in out
    assert geometry(decks[0].read_text())[:2] == ["SLAB", "1"]
    assert "Note: " not in out.split(QUESTION, 1)[1].split("Created", 1)[0]


def test_the_custom_path_answered_no_writes_nothing(tmp_path):
    # no to saving the options, to the reduced structure (when it is asked) and to group 1
    proc, out, decks = convert(tmp_path, "shift-no", shifted_hbn(0, 1), stdin=CUSTOM_2D + "n\n" * 3, options=False)
    assert QUESTION in out, out
    assert decks == [], out
    assert "hBN_shift_SLAB_OPT_symm_HSE06-D3_POB-TZVP-REV2.d12 was not written; --layer-group N sets the group." in out


def test_layer_group_1_from_the_flag(tmp_path):
    proc, out, decks = convert(tmp_path, "hbn-g1", HBN.read_text(encoding="utf-8"), "--layer-group", "1")
    assert proc.returncode == 0 and len(decks) == 1, out
    block = geometry(decks[0].read_text())
    assert block[:2] == ["SLAB", "1"] and block[3] == "2", block
    assert "SLAB group 78" not in out


def test_the_group_steps_refusal_names_no_options_key(tmp_path):
    proc, out, decks = convert(tmp_path, "dia", DIAMOND.read_text(encoding="utf-8"))
    assert proc.returncode == 1 and decks == [], out
    assert "space group 227 has no unambiguous SLAB group" in out
    assert "options[" not in out
    assert "Give --layer-group N if you know the right one" in " ".join(out.split())


def test_help_lists_the_two_group_flags(tmp_path):
    proc = run_mace("convert", "--help", cwd=tmp_path, env=mace_env(tmp_path))
    assert proc.returncode == 0, proc.stderr
    assert re.search(r"--layer-group N\s", proc.stdout) and re.search(r"--rod-group N\s", proc.stdout), proc.stdout
