"""Every text of the Magnetic order control, held once (MAG-SPEC §4.6, §1, §4.1, §6.1, §6.2, §11.2).

The constants ``T1`` ... ``T33`` (``T5A``, ``T5B``, ``T15B`` for the lettered ones) are format strings with named
fields. Where the SPEC gives one text per code, per surface or per case the constant is a mapping of those texts;
a button's label is in ``BUTTONS`` under the text's name. GUI texts use μ, × and the true minus sign; command-line
texts write ``x`` for × (``cli_text`` turns a shared text into its command-line form). A refusal never ends in a
period (it is printed after ``mace <command>:``).

``block(reason, numbers)`` turns a reason of ``mace.magnetic.orderings.search`` (its ``blocked`` and ``capped``
entries) into the text and the action the list shows.

The texts that are a code's own (T-16 and T-17 per code, "Not set"'s sentence in ``CHOICES``, the question's list,
prompts and the answer that goes back one prompt) are members of that code's backend (``magnetic_texts``, CODES
L5); ``for_code(code)`` gives them.

Standard library only at import; ``for_code`` reads the code's backend.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

__all__ = ["T1", "T2", "T3", "T4", "T5A", "T5B", "T6", "T7", "T8", "T9", "T10", "T11", "T12", "T13", "T14",
           "T15", "T15B", "T16", "T18", "T19", "T20", "T21", "T22", "T23", "T24", "T25", "T26", "T27",
           "T28", "T29", "T30", "T31", "T32", "T33", "HINT", "BUTTONS", "CHOICES", "ORDER_LABELS",
           "CELL_LABELS", "GRAYED_LAMMPS", "TABLE", "SAVED_NOTE", "block", "cli_text", "where", "for_code",
           "LOCK_NOTE", "LOCK_NOTE_ENERGY", "LOCK_ROUNDED", "NO_LOCK", "LOCK_PROMPT", "LOCK_WRONG", "LOCK_QE",
           "LOCK_OPT_CHILD", "ORDER_NOTE", "ORDER_NOTE_PATTERN", "ORDER_ADVICE", "LOCK_TO_END"]

T1 = "In {G} both {El} sites are equivalent, so they cannot take opposite moments. Reduce the symmetry to {H}?"
T2 = ("In {G} the {n} {El} sites are equivalent, so they cannot take different moments. Set them separately? "
      "MACE then writes the input in the highest symmetry that keeps your moments.")
T3 = {"lowered": "Symmetry with these moments: {H} ({H_number}), lowered from {G} ({G_number}).",
      "unchanged": "Symmetry with these moments: {G} ({G_number}), unchanged."}
T4 = "lower than {G} ({number}): the input is written in {H}"
T5A = ("No antiferromagnetic ordering fits this cell: it holds one {El} site, and one site cannot point both "
       "ways. Search larger cells?")
T5B = "No antiferromagnetic ordering fits this cell without repeating a smaller one. Search larger cells?"
T6 = ("No ferrimagnetic ordering fits {where}: every ordering here has equal up and down moments. Search larger "
      "cells, or change a starting moment under Starting moments.")
T7 = {"one": "{n} {class} ordering in {where}.", "several": "{n} {class} orderings in {where}."}
T8 = "These are starting patterns. A run can end in another state, and the true order may need a larger cell."
T9 = ("Showing the first 200 of {N} orderings (smallest cells and highest symmetry first). Narrow the search to "
      "see the rest.")
T10 = ("This cell has {N} magnetic sites and about {count} orderings, too many to list (the limit is 16 sites). "
       "Choose a smaller cell, or turn magnetic sites off under Starting moments.")
T11 = "Searched cells up to {k}× only: larger cells hold more than 16 magnetic sites."
T12 = ("At 1e-3 Å this structure has {loose}; at the tolerance used ({tol} Å) it has {G}, so more atoms count as "
       "different sites.")
T13 = "CRYSTAL writes a slab, chain or molecule with starting spins without symmetry."
T14 = {"gui": "{n} orderings are selected; one Write Input writes at most 24 for one structure.",
       "cli": "{n} orderings are selected; one run writes at most 24 for one structure"}
T15 = "Magnetic order and {other} both set starting moments: give one"
#: T-15c (MAG-SPEC §6.1): a typed ``--magnetic-order not-set`` with another typed magnetic flag
T15C = ("--magnetic-order not-set writes today's input and takes no other magnetic flag: drop {flag}, or choose an "
        "order")
T15B = {"cli": ("Magnetic order {Order} needs a spin-polarized calculation: drop --no-spin-polarized, or choose "
                "Nonmagnetic"),
        "gui": "Magnetic order {Order} needs a spin-polarized calculation: turn Spin polarized on, or choose Nonmagnetic"}
#: T-16 of a file with its own moments; the code's own T-16 and T-17 are ``for_code(code)["T16"]`` and ``["T17"]``
T16 = {"file": "Not set: the file's own moments ({list})"}
T18 ="A follow-up keeps its parent's cell and symmetry. To try another ordering, set it up from the structure."
T19 = "Set by Magnetic order: Nonmagnetic"
T20 = ("CRYSTAL uses only the direction (up or down) of each starting moment; the size decides whether an ordering "
       "counts as antiferromagnetic or ferrimagnetic.")
T21 = "The pattern was flipped as a whole so that the first magnetic atom is up; it is the same state."
T22 = {"gui": "Cells up to 2× the primitive cell hold {n} more.",
       "cli": "Note: cells up to 2x the primitive cell hold {n} more: --magnetic-cell 2x"}
T23 = "{El}: {n} atoms made equivalent again at {m} μB (was {list})"
T24 = ("{n} electrons per cell is odd; without spin this is a half-filled band. Choose Ferromagnetic or Not set for "
       "an open-shell state.")
T25 = "Nonmagnetic is a calculation without spin: drop --spin-polarized, or choose another magnetic order"
T26 = "{n} orderings fit; name the ones to write with --magnetic-pick (ids, numbers, all or first:N)"
T27 = {"gui": ("Not sure whether it is magnetic? Write Ferromagnetic and Nonmagnetic and compare their energies in "
               "the Database."),
       "cli": ("Not sure whether it is magnetic? Write Ferromagnetic and Nonmagnetic and",
               "compare their energies in the Database (mace database --action orderings).")}
T28 = {"one": "{file} holds {El}, which can carry a magnetic moment.",
       "several": "{file} holds {El}, which can carry magnetic moments.",
       "folder": "{k} of {n} files hold elements that can carry a magnetic moment ({El})."}
T29 = {"parent": "Not set: as the parent ({id}, {class})",
       "no_spin": "Not set: as the parent (no spin)",
       "spins": "Not set: the parent's starting spins"}
T30 = "Nonmagnetic changes the spin state, so this input cannot restart from the parent's density matrix."
T31 = {"ordering": "This is {id} of cells up to {n}×: {description}.",
       "ferromagnetic": "This is the ferromagnetic state."}
T32 = "Numbers are the order in this list."
#: the batch summary (MAG-SPEC §11.2; MAG-c, MAG-d and MAG-j read these fourteen keys)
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
#: the parts of ``T33["closing"]``, each left out at 0
T33_PARTS = {"orderings": "{k} with orderings ({m} inputs)", "own_moments": "{k} from its own moments",
             "as_usual": "{k} as usual", "nothing": "{k} with nothing"}

#: the hint under the Magnetic order row (round 233)
HINT = T27

#: the buttons of the texts that have one
BUTTONS = {"T1": "Reduce symmetry to {H}", "T2": "Set separately", "T5A": "Search cells up to 2×",
           "T5B": "Search cells up to 2×", "T6": "Search cells up to 4×", "T12": "Save Symmetrized Copy…",
           "T22": "Show them"}

#: the six choices in the SPEC's order: (value, label, sentence); "Not set"'s sentence is the code's own
#: (None here: ``for_code(code)["NOT_SET"]``)
CHOICES = (
    ("not-set", "Not set", None),
    ("nonmagnetic", "Nonmagnetic",
     "No spin: every orbital is doubly occupied. Fastest. For materials without unpaired electrons."),
    ("ferromagnetic", "Ferromagnetic", "Every magnetic atom starts with its moment up."),
    ("antiferromagnetic", "Antiferromagnetic", "Moments start up and down and cancel."),
    ("ferrimagnetic", "Ferrimagnetic", "Moments start up and down and do not cancel."),
    ("custom", "Custom", "You set the starting moment of each element or atom."),
)

#: the numbered list of the question (MAG-SPEC §6.2) is the code's own: ``for_code(code)["CHOICE_LIST"]``
#: the folder form's sixth entry (Custom names atoms of one structure)
CUSTOM_FOLDER = "  6: Custom (not available: one structure at a time)"

ORDER_LABELS = {value: label for value, label, _ in CHOICES}
#: the "Search in" choices: GUI label, command-line label
CELL_LABELS = {"this": ("This cell", "This cell"),
               "2x": ("Cells up to 2× the primitive cell", "Cells up to 2x the primitive cell"),
               "4x": ("Cells up to 4× the primitive cell", "Cells up to 4x the primitive cell"),
               "supercell": ("A supercell…", "A supercell")}

#: the LAMMPS row's grayed reason (MAG-SPEC §4.1)
GRAYED_LAMMPS = ("LAMMPS runs force fields and machine-learned potentials here, which carry no spin, so magnetic "
                 "order does not apply.")

#: the command-line table of one structure (MAG-SPEC §6.1): the header, the row and its column widths, the Note
TABLE = {
    "header": "Magnetic orderings of {file} ({group}, {moments}), {where}.",
    "row": "{number:>3}: {id:<6} {sites:<18}{net:>5}   {symmetry:<14} {cell}",
    "description": "  {description}",
    "note": "Note: these are starting patterns; a run can end in another state, and the true order may need a "
            "larger cell.",
    "fm_sites": "{count} {El} up",
    "sites": "{up} up {down} down",
    "net": "{net} μB",
    "operations": "{n} of {total} operations",
}

#: the Note for what an options file does not keep (MAG-SPEC §6.1 "Option files")
SAVED_NOTE = ("Note: the options file does not keep {what}: they name atoms or list positions of one structure.")

#: what an options file leaves out, for ``SAVED_NOTE``
LEFT_OUT = {"supercell": "the supercell", "pick": "the orderings {value}", "moments": "the moments of {value}"}

#: the study's own sentences (MAG-SPEC §5.2): refusals end without a period
BAD_ORDER = ("{value} is not a magnetic order: choose not-set, nonmagnetic, ferromagnetic, antiferromagnetic, "
             "ferrimagnetic or custom")
BAD_MOMENT = "{value} is not a starting moment: give El=MUB, Site=MUB or N=MUB"
UNKNOWN_PICK = "{value} names no ordering of this list ({ids})"
EXISTS = "{id} is already written in {folder}: pick another ordering, or overwrite it"
NO_STUDY = "{folder} holds no magnetic study"
RENAMED = "Note: {listed} of this list is written as {id}: the study already has {article} {listed}."
MCIF_HEADER = {"made": "Magnetic ordering {id} ({class}) of {source}, written by MACE",
               "request": "Request: {request}; listed as {listed_as}"}

#: a magnetic flag given without an order (never dropped without a word: V1-MAG-b-10)
NEEDS_ORDER = "{flag} needs --magnetic-order"
#: Custom with a searched cell: a custom pattern is set on this cell or a supercell (MAG-SPEC §4.1, "Search in"); the
#: command line's refusal is ``mace.magnetic.cli.CUSTOM_CELL``
CUSTOM_CELL = "Custom sets the moments on this cell or a supercell."
#: the order values in ``--help`` (V1-MAG-b-11)
ORDER_HELP = "{help}; one of {values}"

# --- Hold the starting net spin (CRYSTAL's SPINLOCK for an ordering with a net moment) ---------------------------
LOCK_NOTE = "Note: {id}: SPINLOCK {n} for {c} SCF cycles (the net of the starting moments: {detail}{rounded})"
LOCK_NOTE_ENERGY = ("Note: {id}: SPINLOCK {n} {c}, held until the SCF energy changes by less than 1e{c} Ha (the net "
                    "of the starting moments: {detail}{rounded})")
LOCK_ROUNDED = "; {x:g} rounded to {n}, the nearest value {N} electrons allow"
_LOCK_HOW = ("To have CRYSTAL hold this {class} start for its first SCF cycles, give each magnetic element's moment "
             "with --magnetic-moment {El}=MUB (MUB: its moment in μB).")
NO_LOCK = {
    "table": "Note: {id}: no spin lock: the starting moments are MACE's default ions ({ions}). " + _LOCK_HOW,
    "oxidation": ("Note: {id}: no spin lock: the starting moments come from the file's oxidation numbers ({ions}). "
                  + _LOCK_HOW),
    "smear": ("Note: {id}: no spin lock: the deck uses SMEAR, and a lock forces a gap between the alpha and beta "
              "levels, which is wrong for a conductor. Give --magnetic-lock-cycles to lock it anyway."),
    "opt": ("Note: {id}: no spin lock in a geometry optimization: under a lock CRYSTAL does not ensure the true SCF "
            "convergence of each point (CRYSTAL23 manual p. 128). Give --magnetic-lock-cycles to lock it anyway."),
}
LOCK_PROMPT = ("Hold the starting net spin for how many SCF cycles (SPINLOCK; 0: off; an optimization takes it only "
               "if typed) [10]: ")
LOCK_WRONG = "Enter a whole number of SCF cycles (0: off)."
LOCK_QE = ("--magnetic-lock-cycles is CRYSTAL's (SPINLOCK): Quantum ESPRESSO has no cycle-count spin lock here and "
           "starts from the study's moments; drop it")
LOCK_OPT_CHILD = ("Note: SPINLOCK {n} {c} of the parent left out of this geometry optimization (CRYSTAL23 manual "
                  "p. 128: under a lock the true SCF convergence of each point is not ensured); give --spinlock to "
                  "keep it")
#: the stored row's note of a study run (``magnetic_order_note``)
ORDER_NOTE = "{id} ended {state}, not {asked} as it started."
ORDER_NOTE_PATTERN = "{id} ended {state}, but not in the pattern it started from."
ORDER_ADVICE = ("To hold a {asked} start in CRYSTAL, give each magnetic element's moment (Starting moments in "
                "Setup, or mace convert's starting moment): MACE then locks the total spin for the first SCF cycles.")
LOCK_TO_END = ("{id} converged while its spin lock held, so its moment did not float: run it again with fewer "
               "cycles of Hold the starting net spin.")


def plural(text: str) -> str:
    """``text`` with the counted words of the folder texts in the singular where their count is 1 ("1 structure",
    "1 input", "1 of 2 files holds"), and "their own" for more than one file of own moments."""
    import re
    text = re.sub(r"(?<![\d.])1 structures\b", "1 structure", text)
    text = re.sub(r"(?<![\d.])1 inputs\b", "1 input", text)
    text = re.sub(r"(?<![\d.])1 of (\d+) files hold\b", r"1 of \1 files holds", text)
    text = re.sub(r"(?<![\d.])([2-9]|\d\d+) from its own moments", r"\1 from their own moments", text)
    return text


#: the folder rule's refusals (MAG-SPEC §11.2)
FOLDER = {"custom": "Custom names atoms of one structure: convert that file alone",
          "supercell": "a supercell fits one structure: for a folder search this cell, 2x or 4x",
          "moments": "site and atom moments name atoms of one structure: for a folder give moments by element"}
#: the rule in the folder summary's header (MAG-SPEC §11.2)
RULE = {"first": "first {n} for each", "all": "all for each", "fm": "with the ferromagnetic state",
        "nm": "with the nonmagnetic calculation",
        "both": "with the ferromagnetic state and the nonmagnetic calculation"}

#: the question's wrong-answer sentences (MAG-SPEC §6.2); its prompts are the code's own:
#: ``for_code(code)["PROMPTS"]``
WRONG ={"order": "Enter a number from 1 to 6.", "order_folder": "Enter a number from 1 to 5.",
         "cell": "Enter a number from 1 to 4.",
         "cell_folder": "Enter a number from 1 to 3.", "yes_no": "Enter y or n.",
         "pick": "Enter numbers from the list, or all.", "pick_folder": "Enter all, or first and a number.",
         "supercell": "Enter three integers, or nine for a matrix.", "moment": "Enter a number in μB.",
         "moment_split": "Enter a number in μB, or s."}
#: the "Search in" list of the question (a folder: no supercell)
CELL_LIST = ("  1: This cell", "  2: Cells up to 2x the primitive cell", "  3: Cells up to 4x the primitive cell",
             "  4: A supercell")
CELL_FOLDER = "  4: A supercell (not available: one structure at a time)"

#: where a search looked, by cell choice (GUI form; ``cli_text`` gives the command-line form)
_WHERE = {"this": "this cell", "1x": "cells up to 1×", "2x": "cells up to 2× the primitive cell",
          "4x": "cells up to 4× the primitive cell", "supercell": "the {a}×{b}×{c} supercell"}


def where(cell: str, supercell: Any = None, *, short: bool = False) -> str:
    """The searched cell in words: "this cell", "cells up to 2× the primitive cell" ("cells up to 2×" with
    ``short``), "the 2×1×1 supercell" (a matrix that is not diagonal: "this supercell")."""
    cell = str(cell or "this")
    if cell == "supercell":
        diag = _diagonal(supercell)
        return "the {a}×{b}×{c} supercell".format(a=diag[0], b=diag[1], c=diag[2]) if diag else "this supercell"
    if cell in ("1x", "2x", "4x"):
        return "cells up to %s×" % cell[0] if short else _WHERE[cell]
    return _WHERE["this"]


def _diagonal(supercell: Any):
    if supercell is None:
        return None
    values = []
    for item in (supercell if not isinstance(supercell, str) else supercell.replace(",", " ").split()):
        values.extend(item if isinstance(item, (list, tuple)) else [item])
    try:
        ints = [int(v) for v in values]
    except (TypeError, ValueError):
        return None
    if len(ints) == 3:
        return ints
    if len(ints) == 9 and all(ints[i] == 0 for i in (1, 2, 3, 5, 6, 7)):
        return [ints[0], ints[4], ints[8]]
    return None


def cli_text(text: str) -> str:
    """A shared text in its command-line form: ``x`` for ×, ``-`` for the minus sign."""
    return str(text).replace("×", "x").replace("−", "-")


def block(reason: str, numbers: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """``{"text", "action": {"label", "set"} | None}`` for a reason of ``orderings.search``'s ``blocked`` and
    ``capped`` lists (``numbers``: that entry): ``no_afm_one_site`` T-5a, ``no_afm_translation`` T-5b,
    ``no_fim_equal`` T-6, ``list_cut`` T-9, ``too_many_sites`` T-10, ``sweep_cut`` T-11; None for another
    reason."""
    n = dict(numbers or {})
    to_2x = {"label": BUTTONS["T5A"], "set": {"magnetic.cell": "2x"}}
    if reason == "no_afm_one_site":
        return {"text": T5A.format(El=n.get("element", "")), "action": to_2x}
    if reason == "no_afm_translation":
        return {"text": T5B, "action": dict(to_2x)}
    if reason == "no_fim_equal":
        cell = n.get("cell", "this")
        action = {"label": BUTTONS["T6"], "set": {"magnetic.cell": "4x"}} if n.get("larger") else None
        return {"text": T6.format(where=where(cell, n.get("supercell"), short=True)), "action": action}
    if reason == "list_cut":
        return {"text": T9.format(N="{:,}".format(int(n.get("count", 0)))), "action": None}
    if reason == "too_many_sites":
        return {"text": T10.format(N=int(n.get("sites", 0)), count="{:,}".format(int(n.get("count", 0)))),
                "action": None}
    if reason == "sweep_cut":
        return {"text": T11.format(k=int(n.get("searched", 0))), "action": None}
    return None


def for_code(code: str) -> Mapping[str, Any]:
    """The texts that are ``code``'s own (its backend's ``magnetic_texts``, MAG-SPEC §4.6, §6.2): ``T16`` and
    ``T17``, ``NOT_SET`` ("Not set"'s sentence of ``CHOICES``), the question's ``CHOICE_LIST`` and ``PROMPTS``, and
    ``BACK``, the answer that goes back one prompt (None where none does). KeyError for a code without them."""
    from mace.magnetic import code_backend
    found = getattr(code_backend(code), "magnetic_texts", None)
    if found is None:
        raise KeyError(code)
    return found
