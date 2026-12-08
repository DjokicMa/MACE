"""The opt2d12 follow-up writer (REVIEW-FIX-P3-ab B1, B3).

1. A follow-up keeps its parent's own dispersion records. The dispersion-form refusal (a form CRYSTAL23 does not
   run with a functional, ``d12_constants.DISPERSION_FORM_REFUSED``) is for records MACE itself would write, a form
   named in a config file or at the prompt. A parent that carries its own GRIMME or DFTD3 records of such a form is
   written with them, as before the refusal existed. Expected values: the child's dispersion lines are the parent
   deck's own lines, read from the parent file here; the whole child equals the deck the tree before the refusal
   wrote (``tests/data/fix_p3r/``, its README says how each was made) with the one listed change made since, the
   parent's ATOMSPIN record before the last END (``tests/data/listed_changes/FP3-atomspin-follow-up.json``), again
   read from the parent file. ``mace_cli opt2d12`` runs as a subprocess.
2. The three writers that change a written deck in place (the carried ATOMSPIN record) write with the newline mode
   they read with, so a deck with ``\\r\\n`` line ends keeps them on every platform.
"""
import json
import subprocess
import sys

import pytest

from helpers import REPO_ROOT
from test_fix_p3b_whole import MACE_CLI, TIMEOUT, _env

AFM = REPO_ROOT / "tests" / "data" / "crystal_mag" / "m117qm_cry_nio_afm_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2.d12"
DATA = REPO_ROOT / "tests" / "data" / "fix_p3r"

# The parent's own records, by the form they write (GRIMME and DFTD3 VERSION 2: D2; VERSION 3: zero damping;
# ABC: the three-body term; CRYSTAL23 manual p. 152-153).
BLOCKS = {
    "grimme": ("D2", ["GRIMME", "0.75 20. 25.", "2", "28 10.80 1.562", "8 0.70 1.342"]),
    "v2_s6": ("D2", ["DFTD3", "VERSION", "2", "S6", "0.75", "END"]),
    "v2": ("D2", ["DFTD3", "VERSION", "2", "END"]),
    "v3": ("D3ZERO", ["DFTD3", "VERSION", "3", "END"]),
    "v3_abc": ("D3ZERO-3B", ["DFTD3", "VERSION", "3", "ABC", "END"]),
    "v4_abc": ("D3BJ-3B", ["DFTD3", "VERSION", "4", "ABC", "END"]),
}
# The functionals each form is refused with (the table's keys, written out: 12 pairs and B97's four)
REFUSED = {"D2": ("HSE06", "HSEsol", "LC-wPBE", "M06", "mPW1PW91", "B97"), "D3ZERO": ("mPW1PW91", "B97"),
           "D3ZERO-3B": ("mPW1PW91", "B97"), "D3BJ-3B": ("M06", "mPW1PW91", "B97")}
CASES = [(functional, name) for name, (form, _) in BLOCKS.items() for functional in REFUSED[form]]


def test_the_cases_cover_the_refusal_table():
    from mace.codes.crystal.d12.d12_constants import DISPERSION_FORM_REFUSED
    assert {(form, f) for form, names in REFUSED.items() for f in names} == set(DISPERSION_FORM_REFUSED)
    assert sorted(p.name for p in DATA.glob("*.d12")) == sorted(f"{f}_{name}.d12" for f, name in CASES)


def _parent(work, functional, name):
    """The AFM NiO deck with ``functional`` and the block ``name`` after ENDDFT, as ``p.d12`` in ``work``."""
    text = AFM.read_text()
    assert text.count("HSE06-D3\n") == 1 and text.count("ENDDFT\n") == 1
    work.mkdir()
    (work / "p.d12").write_text(text.replace("HSE06-D3\n", functional + "\n").replace(
        "ENDDFT\n", "ENDDFT\n" + "".join(line + "\n" for line in BLOCKS[name][1])))
    return work / "p.d12"


def _follow_up(tmp_path, work, *args):
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d12", "--d12-file", "p.d12", *args],
                       cwd=str(work), env=_env(tmp_path), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=TIMEOUT)
    return p, sorted(d for d in work.glob("*.d12") if d.name != "p.d12")


def _own_records(deck):
    """The lines of a deck between ENDDFT and TOLINTEG: where these parents carry their dispersion records."""
    lines = deck.read_text().splitlines()
    return lines[lines.index("ENDDFT") + 1:lines.index("TOLINTEG")]


def _recorded(functional, name, parent):
    """The recorded deck with the parent's starting spins (its three ATOMSPIN lines) before the last END."""
    lines = (DATA / f"{functional}_{name}.d12").read_text().splitlines(keepends=True)
    spins = parent.read_text().splitlines()
    i = spins.index("ATOMSPIN")
    assert spins[i:i + 3] == ["ATOMSPIN", "2", "1 1 2 -1"] and lines[-1] == "END\n" and "ATOMSPIN\n" not in lines
    return "".join(lines[:-1] + [line + "\n" for line in spins[i:i + 3]] + lines[-1:]).encode()


@pytest.mark.parametrize("functional, name", CASES, ids=[f"{f}-{n}" for f, n in CASES])
def test_a_follow_up_keeps_its_parents_own_dispersion_records(tmp_path, functional, name):
    parent = _parent(tmp_path / "w", functional, name)
    assert _own_records(parent) == BLOCKS[name][1]
    p, children = _follow_up(tmp_path, tmp_path / "w", "--non-interactive", "--calc-type", "SP")
    assert p.returncode == 0 and len(children) == 1, (p.stdout + p.stderr)[-2000:]
    (child,) = children
    assert _own_records(child) == _own_records(parent)
    assert child.read_bytes() == _recorded(functional, name, parent)


@pytest.mark.parametrize("config", [{}, {"dispersion_form": "D2"}], ids=["no-form", "the-parents-form"])
def test_the_config_route_keeps_them_too(tmp_path, config):
    """A config file that names no form, or the form the parent's records already are: the same deck."""
    parent = _parent(tmp_path / "w", "HSE06", "grimme")
    (tmp_path / "w" / "cfg.json").write_text(json.dumps(dict(config, calculation_type="SP")))
    p, children = _follow_up(tmp_path, tmp_path / "w", "--config-file", "cfg.json")
    assert p.returncode == 0 and len(children) == 1, (p.stdout + p.stderr)[-2000:]
    assert children[0].read_bytes() == _recorded("HSE06", "grimme", parent)


def test_guard_another_refused_form_named_in_the_config_is_still_refused(tmp_path):
    """The parent's records are D3(BJ) with the three-body term; the config asks for D2, which MACE would write
    itself and CRYSTAL23 does not run with M06: refused as before, nothing written (green before and after)."""
    from mace.codes.crystal.d12.d12_constants import DISPERSION_FORM_REFUSED
    _parent(tmp_path / "w", "M06", "v4_abc")
    (tmp_path / "w" / "cfg.json").write_text(json.dumps({"calculation_type": "SP", "dispersion_form": "D2"}))
    p, children = _follow_up(tmp_path, tmp_path / "w", "--config-file", "cfg.json")
    assert p.returncode == 1 and not children, (p.stdout + p.stderr)[-2000:]
    assert DISPERSION_FORM_REFUSED[("D2", "M06")] in p.stdout + p.stderr


# --- 2: the newline mode of the in-place writers -----------------------------------------------------------------------

def _crlf_pair(tmp_path):
    """The AFM deck with \\r\\n line ends as the parent, and the same deck without its ATOMSPIN record as the child
    a follow-up has just written: (parent path, child path, parent bytes, child bytes)."""
    lines = AFM.read_text().splitlines()
    i = lines.index("ATOMSPIN")
    assert lines[i:i + 3] == ["ATOMSPIN", "2", "1 1 2 -1"] and lines[i + 3] == "END"
    with_spins = "".join(line + "\r\n" for line in lines).encode()
    without = "".join(line + "\r\n" for line in lines[:i] + lines[i + 3:]).encode()
    parent, child = tmp_path / "parent.d12", tmp_path / "child.d12"
    parent.write_bytes(with_spins)
    child.write_bytes(without)
    return parent, child, with_spins, without


@pytest.fixture
def part_opens(monkeypatch):
    """The newline argument of every open() of a deck's part file (``atomic_deck``)."""
    import builtins
    from mace.codes.crystal.d12 import d12_writer
    seen = []

    def spy(path, mode="r", *args, **kwargs):
        if str(path).endswith(".part"):
            seen.append(kwargs.get("newline"))
        return builtins.open(path, mode, *args, **kwargs)

    monkeypatch.setattr(d12_writer, "open", spy, raising=False)
    return seen


def test_the_in_place_writers_write_with_the_newline_mode_they_read_with(tmp_path, part_opens):
    """The record moves; every other byte of a \\r\\n deck stays (on Linux the bytes held before as well: text mode
    translates nothing here; the open()'s newline argument is what differs, and what a Windows run depends on)."""
    from mace.codes.crystal.d12 import CRYSTALOptToD12 as O
    parent, child, with_spins, without = _crlf_pair(tmp_path)
    assert O.carry_parent_atomspin(str(parent), str(child), {}) is None
    assert child.read_bytes() == with_spins
    before = O.atomspin_out_for_guessp(str(child), str(parent))
    assert before.encode() == with_spins and child.read_bytes() == without
    O.put_deck_back(str(child), before)
    assert child.read_bytes() == with_spins
    assert part_opens == ["", "", ""]


def test_guard_other_decks_are_opened_as_before(tmp_path, part_opens):
    """atomic_deck's default is unchanged: a caller that names no newline mode opens its part file as before."""
    from mace.codes.crystal.d12.d12_writer import atomic_deck
    with atomic_deck(str(tmp_path / "x.d12")) as fh:
        fh.write("END\n")
    assert part_opens == [None] and (tmp_path / "x.d12").read_bytes() == b"END\n"


# --- 3: "atomspin" in an opt2d12 config (REVIEW-FIX-P3-ab B5) ---------------------------------------------------------
# A follow-up keeps its parent's starting spins; "atomspin": "none" drops them. Any other value used to be ignored
# and reported as kept. It is refused before a deck is written, for a DFT parent and a UHF parent alike.

def _atomspin(deck):
    lines = deck.read_text().splitlines()
    return lines[lines.index("ATOMSPIN"):lines.index("ATOMSPIN") + 3] if "ATOMSPIN" in lines else None


def _afm(work, uhf=False):
    """The AFM NiO deck as ``p.d12`` in ``work``; with ``uhf``, its DFT block replaced by the UHF keyword."""
    text = AFM.read_text()
    if uhf:
        dft = "DFT\nSPIN\nHSE06-D3\nXLGRID\nENDDFT\n"
        assert text.count(dft) == 1
        text = text.replace(dft, "UHF\n")
    work.mkdir()
    (work / "p.d12").write_text(text)
    return work / "p.d12"


def _with_config(tmp_path, work, config):
    (work / "cfg.json").write_text(json.dumps(config))
    return _follow_up(tmp_path, work, "--config-file", "cfg.json")


@pytest.mark.parametrize("uhf", [False, True], ids=["dft-parent", "uhf-parent"])
@pytest.mark.parametrize("value, kind", [([1, -1], "a list"),
                                         ("afm", "the text 'afm'"), (1, "the number 1"), (None, "null")],
                         ids=["list", "text", "number", "null"])
def test_an_atomspin_value_other_than_none_is_refused_on_the_config_route(tmp_path, uhf, value, kind):
    _afm(tmp_path / "w", uhf)
    p, children = _with_config(tmp_path, tmp_path / "w", {"calculation_type": "SP", "atomspin": value})
    text = p.stdout + p.stderr
    assert p.returncode == 1 and not children, text[-2000:]
    assert "the parent's starting spins are kept" not in text
    (line,) = [ln for ln in text.splitlines() if "Not writing" in ln]
    assert f'"atomspin": {kind}' in line and '"atomspin": "none"' in line, line
    assert "keeps the parent's starting spins" in line and "not supported in a follow-up yet" in line, line


@pytest.mark.parametrize("uhf", [False, True], ids=["dft-parent", "uhf-parent"])
def test_a_map_of_cif_site_labels_is_refused_on_the_config_route(tmp_path, uhf):
    """Since F456-128 a map replaces the parent's spins, by the deck's atom numbers or elements
    (tests/test_fix_p456b_atomspin.py); a CIF's site labels name no atom of a follow-up's deck: refused as before."""
    _afm(tmp_path / "w", uhf)
    p, children = _with_config(tmp_path, tmp_path / "w", {"calculation_type": "SP", "atomspin": {"Ni1": -1, "Ni2": 1}})
    text = p.stdout + p.stderr
    assert p.returncode == 1 and not children, text[-2000:]
    assert "the parent's starting spins are kept" not in text
    (line,) = [ln for ln in text.splitlines() if "Not writing" in ln]
    assert "'atomspin' in a follow-up takes N=spin" in line and "not 'Ni1=-1'" in line, line


@pytest.mark.parametrize("uhf", [False, True], ids=["dft-parent", "uhf-parent"])
def test_guard_none_and_no_key_write_the_decks_they_wrote(tmp_path, uhf):
    """Green before and after: without the key the child carries the parent's record (the parent's own lines),
    with "none" (any case) it has none, and the two decks differ in nothing else."""
    parent = _afm(tmp_path / "a", uhf)
    p, (kept,) = _with_config(tmp_path, tmp_path / "a", {"calculation_type": "SP"})
    assert p.returncode == 0 and _atomspin(kept) == _atomspin(parent) == ["ATOMSPIN", "2", "1 1 2 -1"]
    for n, value in enumerate(("none", "None")):
        _afm(tmp_path / f"b{n}", uhf)
        q, (dropped,) = _with_config(tmp_path, tmp_path / f"b{n}", {"calculation_type": "SP", "atomspin": value})
        assert q.returncode == 0 and _atomspin(dropped) is None, (q.stdout + q.stderr)[-2000:]
        lines = kept.read_text().splitlines(keepends=True)
        i = lines.index("ATOMSPIN\n")
        assert dropped.read_text() == "".join(lines[:i] + lines[i + 3:])
