"""MAG-b row 3: every text of the Magnetic order control, held once in ``mace.magnetic.texts`` (MAG-SPEC §4.6).

This file is the pin: it holds each text literally as the SPEC gives it (T-1 to T-33, the six choices and their
list lines, the LAMMPS reason, the fourteen keys of T-33), with the SPEC's alternatives as the mapping keys the
module names. Where the module departs from the SPEC's letter it is said here: a refusal ends without a period
(T-15, T-15b, T-14's command-line form; ``uxr2-impl-common.md`` §7 rule 2); a button's label is in ``BUTTONS``;
"ordering(s)" is a real plural (T-7). Then a lint over the whole module (no option key, no flag in a GUI text, no
"ATOMSPIN", no positional field, no refusal ending in a period, no list or hint line over 79 columns, nothing that
says a run "finds its own" moments) and the import law of ``texts`` and ``specs``.

A code's own texts (T-16 and T-17 per code, "Not set"'s sentence, the question's list and prompts) are its backend's
(``texts.for_code``, CODES L5, MAG-L5); the pins and the lint read them there under the SPEC's names.
"""
import json
import os
import re
import string
import subprocess
import sys
from pathlib import Path

import pytest

from mace.magnetic import texts

REPO = Path(__file__).resolve().parent.parent

SPEC = {
    "T1": "In {G} both {El} sites are equivalent, so they cannot take opposite moments. Reduce the symmetry to {H}?",
    "T2": "In {G} the {n} {El} sites are equivalent, so they cannot take different moments. Set them separately? "
          "MACE then writes the input in the highest symmetry that keeps your moments.",
    "T3": {"lowered": "Symmetry with these moments: {H} ({H_number}), lowered from {G} ({G_number}).",
           "unchanged": "Symmetry with these moments: {G} ({G_number}), unchanged."},
    "T4": "lower than {G} ({number}): the input is written in {H}",
    "T5A": "No antiferromagnetic ordering fits this cell: it holds one {El} site, and one site cannot point both "
           "ways. Search larger cells?",
    "T5B": "No antiferromagnetic ordering fits this cell without repeating a smaller one. Search larger cells?",
    "T6": "No ferrimagnetic ordering fits {where}: every ordering here has equal up and down moments. Search larger "
          "cells, or change a starting moment under Starting moments.",
    "T7": {"one": "{n} {class} ordering in {where}.", "several": "{n} {class} orderings in {where}."},
    "T8": "These are starting patterns. A run can end in another state, and the true order may need a larger cell.",
    "T9": "Showing the first 200 of {N} orderings (smallest cells and highest symmetry first). Narrow the search to "
          "see the rest.",
    "T10": "This cell has {N} magnetic sites and about {count} orderings, too many to list (the limit is 16 sites). "
           "Choose a smaller cell, or turn magnetic sites off under Starting moments.",
    "T11": "Searched cells up to {k}× only: larger cells hold more than 16 magnetic sites.",
    "T12": "At 1e-3 Å this structure has {loose}; at the tolerance used ({tol} Å) it has {G}, so more atoms count "
           "as different sites.",
    "T13": "CRYSTAL writes a slab, chain or molecule with starting spins without symmetry.",
    "T14": {"gui": "{n} orderings are selected; one Write Input writes at most 24 for one structure.",
            "cli": "{n} orderings are selected; one run writes at most 24 for one structure"},
    "T15": "Magnetic order and {other} both set starting moments: give one",
    "T15B": {"cli": "Magnetic order {Order} needs a spin-polarized calculation: drop --no-spin-polarized, or choose "
                    "Nonmagnetic",
             "gui": "Magnetic order {Order} needs a spin-polarized calculation: turn Spin polarized on, or choose "
                    "Nonmagnetic"},
    "T16": {"crystal": "Not set: spin-polarized, no starting pattern; the run starts without moments on the atoms",
            "qe": "Not set: spin-polarized, no starting pattern; the run starts with the same small moment on every "
                  "atom",
            "file": "Not set: the file's own moments ({list})"},
    "T17": {"crystal": "{El} can carry a magnetic moment and no magnetic order is set: the run starts with no spin "
                       "on any atom and normally ends nonmagnetic. Set Magnetic order.",
            "qe": "{El} can carry a magnetic moment and no magnetic order is set: the run starts with a small "
                  "parallel moment on every atom. Set Magnetic order."},
    "T18": "A follow-up keeps its parent's cell and symmetry. To try another ordering, set it up from the structure.",
    "T19": "Set by Magnetic order: Nonmagnetic",
    "T20": "CRYSTAL uses only the direction (up or down) of each starting moment; the size decides whether an "
           "ordering counts as antiferromagnetic or ferrimagnetic.",
    "T21": "The pattern was flipped as a whole so that the first magnetic atom is up; it is the same state.",
    "T22": {"gui": "Cells up to 2× the primitive cell hold {n} more.",
            "cli": "Note: cells up to 2x the primitive cell hold {n} more: --magnetic-cell 2x"},
    "T23": "{El}: {n} atoms made equivalent again at {m} μB (was {list})",
    "T24": "{n} electrons per cell is odd; without spin this is a half-filled band. Choose Ferromagnetic or Not set "
           "for an open-shell state.",
    "T25": "Nonmagnetic is a calculation without spin: drop --spin-polarized, or choose another magnetic order",
    "T26": "{n} orderings fit; name the ones to write with --magnetic-pick (ids, numbers, all or first:N)",
    "T27": {"gui": "Not sure whether it is magnetic? Write Ferromagnetic and Nonmagnetic and compare their energies "
                   "in the Database.",
            "cli": ("Not sure whether it is magnetic? Write Ferromagnetic and Nonmagnetic and",
                    "compare their energies in the Database (mace database --action orderings).")},
    "T28": {"one": "{file} holds {El}, which can carry a magnetic moment.",
            "several": "{file} holds {El}, which can carry magnetic moments.",
            "folder": "{k} of {n} files hold elements that can carry a magnetic moment ({El})."},
    "T29": {"parent": "Not set: as the parent ({id}, {class})", "no_spin": "Not set: as the parent (no spin)",
            "spins": "Not set: the parent's starting spins"},
    "T30": "Nonmagnetic changes the spin state, so this input cannot restart from the parent's density matrix.",
    "T31": {"ordering": "This is {id} of cells up to {n}×: {description}.",
            "ferromagnetic": "This is the ferromagnetic state."},
    "T32": "Numbers are the order in this list.",
}

T33 = {
    "header": "Magnetic order for {n} structures: {rule}.",
    "columns": ("File", "Magnetic", "Writes", "Symmetry left"),
    "as_usual": "as usual (no magnetic element)",
    "own_moments": "the file's own moments",
    "nothing_none_fits": "no {class} ordering fits {where}",
    "nothing_sites": "{n} magnetic sites, the limit is 16",
    "nothing_too_many": "{n} orderings, one run writes at most 24 per structure (use first:N)",
    "nothing": "nothing: {reason}",
    "nothing_with": "{ids}; nothing {class}: {reason}",
    "none_chosen": "{n} orderings fit: none chosen",
    "closing": "This writes {inputs} inputs for {n} structures: {parts}.",
    "confirm": "Write {inputs} inputs for {n} structures? [Y/n] ",
    "need_pick": "name the ones to write with --magnetic-pick (all or first:N)",
    "ids_refused": "ids and numbers name the orderings of one structure: for a folder use all or first:N",
}

BUTTONS = {"T1": "Reduce symmetry to {H}", "T2": "Set separately", "T5A": "Search cells up to 2×",
           "T5B": "Search cells up to 2×", "T6": "Search cells up to 4×", "T12": "Save Symmetrized Copy…",
           "T22": "Show them"}

CHOICES = (
    ("not-set", "Not set",
     {"crystal": "Spin-polarized with no starting pattern (MACE's default). The run starts without moments on the "
                 "atoms.",
      "qe": "Spin-polarized with no starting pattern (MACE's default). The run starts with the same small moment "
            "on every atom."}),
    ("nonmagnetic", "Nonmagnetic",
     "No spin: every orbital is doubly occupied. Fastest. For materials without unpaired electrons."),
    ("ferromagnetic", "Ferromagnetic", "Every magnetic atom starts with its moment up."),
    ("antiferromagnetic", "Antiferromagnetic", "Moments start up and down and cancel."),
    ("ferrimagnetic", "Ferrimagnetic", "Moments start up and down and do not cancel."),
    ("custom", "Custom", "You set the starting moment of each element or atom."),
)

CHOICE_LIST = {
    "crystal": ("  1: Not set (spin-polarized, no starting pattern)", "  2: Nonmagnetic (no spin)",
                "  3: Ferromagnetic", "  4: Antiferromagnetic", "  5: Ferrimagnetic", "  6: Custom"),
    "qe": ("  1: Not set", "  2: Nonmagnetic", "  3: Ferromagnetic", "  4: Antiferromagnetic", "  5: Ferrimagnetic",
           "  6: Custom"),
}

GRAYED_LAMMPS = ("LAMMPS runs force fields and machine-learned potentials here, which carry no spin, so magnetic "
                 "order does not apply.")

#: texts the command line prints (no ×, no true minus, a flag allowed); every other text is the GUI's too
CLI_ONLY = ("T15B.cli", "T15C", "T22.cli", "T25", "T26", "T27.cli", "T14.cli", "T33", "CHOICE_LIST", "CUSTOM_FOLDER",
            "TABLE", "SAVED_NOTE", "NEEDS_ORDER", "ORDER_HELP",
            "NO_LOCK", "LOCK_QE", "LOCK_OPT_CHILD", "LOCK_PROMPT")
#: refusals (printed after "mace <command>:"; no final period)
REFUSALS = ("T15", "T15B.cli", "T15B.gui", "T25", "T26", "T14.cli", "T33.need_pick", "T33.ids_refused")


def _strings(value, name):
    """(dotted name, text) of every string in a constant (mappings and tuples walked)."""
    if isinstance(value, str):
        yield name, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(v, "%s.%s" % (name, k))
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            yield from _strings(v, "%s.%d" % (name, i))


#: the codes whose backends hold texts of their own
CODES = ("crystal", "qe")


def _all_texts():
    for name in dir(texts):
        if name.startswith("_") or not name.isupper() or name in ("HINT",):
            continue
        yield from _strings(getattr(texts, name), name)
    for code in CODES:
        for name, value in texts.for_code(code).items():
            yield from _strings(value, "%s.%s" % (name, code))


def _under(name, prefixes):
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def _text(name):
    """A text in the SPEC's form: the module's, with each code's own form (``texts.for_code``) under its key."""
    own = {code: texts.for_code(code)[name] for code in CODES if name in texts.for_code(code)}
    if not own:
        return getattr(texts, name)
    return dict(own, **getattr(texts, name, {}))


@pytest.mark.parametrize("name", sorted(SPEC))
def test_every_text_equals_the_specs(name):
    assert _text(name) == SPEC[name]


def test_the_fourteen_keys_of_t33():
    assert texts.T33 == T33 and len(texts.T33) == 14


def test_buttons_choices_list_lines_and_the_lammps_reason():
    assert texts.BUTTONS == BUTTONS
    for code in CODES:
        own = texts.for_code(code)["NOT_SET"]
        assert tuple((v, label, own if s is None else s) for v, label, s in texts.CHOICES) == tuple(
            (v, label, s[code] if isinstance(s, dict) else s) for v, label, s in CHOICES)
    assert {code: texts.for_code(code)["CHOICE_LIST"] for code in CODES} == CHOICE_LIST
    assert texts.CUSTOM_FOLDER == "  6: Custom (not available: one structure at a time)"
    assert texts.GRAYED_LAMMPS == GRAYED_LAMMPS
    assert texts.HINT is texts.T27


def test_the_hint_is_the_comparison_sentence():
    assert texts.T27["gui"] == ("Not sure whether it is magnetic? Write Ferromagnetic and Nonmagnetic and compare "
                                "their energies in the Database.")


def test_the_cli_table():
    assert texts.TABLE["header"] == "Magnetic orderings of {file} ({group}, {moments}), {where}."
    assert texts.TABLE["note"] == ("Note: these are starting patterns; a run can end in another state, and the "
                                   "true order may need a larger cell.")
    row = texts.TABLE["row"].format(number=1, id="FM", sites="2 Ni up", net="4 μB", symmetry="Fm-3m (225)",
                                    cell="1x")
    assert row == "  1: FM     2 Ni up            4 μB   Fm-3m (225)    1x"


def test_block_maps_the_search_codes():
    assert texts.block("no_afm_one_site", {"element": "Ni"}) == {
        "text": "No antiferromagnetic ordering fits this cell: it holds one Ni site, and one site cannot point "
                "both ways. Search larger cells?",
        "action": {"label": "Search cells up to 2×", "set": {"magnetic.cell": "2x"}}}
    assert texts.block("no_afm_translation", {})["text"] == SPEC["T5B"]
    assert texts.block("no_fim_equal", {"cell": "this", "larger": True}) == {
        "text": "No ferrimagnetic ordering fits this cell: every ordering here has equal up and down moments. Search "
                "larger cells, or change a starting moment under Starting moments.",
        "action": {"label": "Search cells up to 4×", "set": {"magnetic.cell": "4x"}}}
    fim = texts.block("no_fim_equal", {"cell": "4x", "larger": False})
    assert fim["action"] is None and "fits cells up to 4×:" in fim["text"]
    assert texts.block("list_cut", {"count": 904})["text"].startswith("Showing the first 200 of 904 orderings")
    assert texts.block("too_many_sites", {"sites": 32, "count": 1459018})["text"].startswith(
        "This cell has 32 magnetic sites and about 1,459,018 orderings")
    assert texts.block("sweep_cut", {"searched": 2})["text"] == ("Searched cells up to 2× only: larger cells hold "
                                                                 "more than 16 magnetic sites.")
    assert texts.block("no_such_code", {}) is None


def test_where_and_the_cli_form():
    assert texts.where("this") == "this cell"
    assert texts.where("2x") == "cells up to 2× the primitive cell"
    assert texts.where("4x", short=True) == "cells up to 4×"
    assert texts.where("supercell", [2, 1, 1]) == "the 2×1×1 supercell"
    assert texts.cli_text("cells up to 2× the primitive cell, −2 μB") == "cells up to 2x the primitive cell, -2 μB"


# --- the lint ---------------------------------------------------------------------------------------------------

def test_no_option_key_no_atomspin_no_finds_its_own():
    for name, text in _all_texts():
        assert not re.search(r"magnetic\.[a-z]", text), name
        assert "ATOMSPIN" not in text, name
        assert "finds its own" not in text and "find its own" not in text, name


def test_no_flag_in_a_gui_text_and_real_signs():
    for name, text in _all_texts():
        if _under(name, CLI_ONLY):
            assert "×" not in text and "−" not in text, name
            continue
        assert "--" not in text, name
        assert "muB" not in text and "mu_B" not in text, name


def test_every_field_is_named():
    for name, text in _all_texts():
        for _, field, _, _ in string.Formatter().parse(text):
            assert field is None or (field and not field.isdigit()), (name, text)


def test_no_refusal_ends_in_a_period():
    found = 0
    for name, text in _all_texts():
        if _under(name, REFUSALS):
            found += 1
            assert not text.endswith("."), name
    assert found == len(REFUSALS)


def test_no_list_or_hint_line_over_79_columns():
    lists = tuple(line for code in CODES for line in texts.for_code(code)["CHOICE_LIST"])
    for line in texts.T27["cli"] + lists + (texts.CUSTOM_FOLDER,):
        assert len(line) <= 79, line


def test_a_codes_own_texts_are_its_backends():
    """CODES L5: the texts that differ per code are members of the code's backend; a code without them (LAMMPS),
    a name no code has and no code at all have none, as no table held them before."""
    from mace import codes
    for code in CODES:
        assert texts.for_code(code) is codes.get(code).magnetic_texts
        assert set(texts.for_code(code)) == {"T16", "T17", "NOT_SET", "CHOICE_LIST", "PROMPTS", "BACK"}
    assert texts.for_code("crystal")["BACK"] is None and texts.for_code("qe")["BACK"] == "b"
    for other in ("lammps", "no-such-code", None):
        with pytest.raises(KeyError):
            texts.for_code(other)


# --- the import law ---------------------------------------------------------------------------------------------

HEAVY = ("numpy", "spglib", "ase", "mace.builder", "mace.codes", "mace.core.options")


def _loaded(code):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    script = code + "\nimport json, sys\nprint(json.dumps(sorted(sys.modules)))\n"
    out = subprocess.run([sys.executable, "-c", script], cwd=str(REPO), env=env, capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    mods = json.loads(out.stdout.strip().splitlines()[-1])
    return [m for m in mods if any(m == h or m.startswith(h + ".") for h in HEAVY)]


def test_texts_and_specs_import_nothing_heavy():
    assert _loaded("import mace.magnetic.texts, mace.magnetic.specs\n"
                   "from mace.magnetic import texts\ntexts.block('no_afm_one_site', {'element': 'Ni'})") == []
