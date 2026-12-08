"""The Builder dialogs' labels, units, sections and menu (UX-BLD1, BUILDER_UX_AUDIT.md §4): the 13 generic kinds'
forms as ``builder/form`` answers them, their menu titles, the Builder tables of ``mace.codes.labels``, the 1-based
atom numbers of ``_form`` and of ``record.display_rows`` (M17), with every key, default and range as at the base.

Sources of the expected values (V2):
- every label, section, unit, tier, choice text and menu title: UX-BLD1 §1.2's table (copied, never read from the
  program); the kinds' own titles: the base's (``tests/test_bld_nano.py`` DECLARED, ``tests/test_bld_molecule.py``,
  ``tests/test_bld_fragments.py``), unchanged (they feed the MCP descriptions and ``mace build`` listings);
- keys, types, defaults, choices, constraints and visibility: the sha256 of their canonical JSON at the base
  ``c6fbd8d4`` (step 0, ``OptionSpec.to_dict`` of the fields below, every kind's params and the common seed spec);
- 4.08 Å for Au: ``ase.data.reference_states[79]`` = ``{'symmetry': 'fcc', 'a': 4.08}`` (ASE 3.25.0, read at step
  0); Fe's reference is bcc (``reference_states[26]`` = ``{'symmetry': 'bcc', 'a': 2.87, ...}``), so with fcc the
  kind refuses (``mace.builder.nano._reference``, R-nano-4) and the line stays the element-free one;
- atom 14 shows as 14: the GUI surface counts atoms from 1 and a plan from 0 (``schema._surface``: +1 for every
  surface but a plan), so the dialog's 14 is the stored 13 and is shown again as 14.
"""
import hashlib
import json

import pytest

from mace.builder.base import COMMON_SPECS
from mace.builder.kinds import fragments, molecule, nano
from mace.core.identity import canonical_json
from mace.core.structure import BuildRecord

KINDS = {k.id: k for mod in (nano, molecule, fragments) for k in mod.KINDS}

#: UX-BLD1 §1.2: kind -> its fields in order as (key, section label, label, units, Advanced)
TABLE = {
    "nano.tube": [("tube.element", "Structure", "Element", None, False),
                  ("tube.kind", "Structure", "Type", None, False),
                  ("tube.n", "Structure", "n", None, False),
                  ("tube.m", "Structure", "m", None, False),
                  ("tube.length", "Size", "Length", "unit cells", False),
                  ("tube.bond", "Structure", "Bond length", "Å", True)],
    "nano.ribbon": [("ribbon.edge", "Structure", "Edge", None, False),
                    ("ribbon.width", "Size", "Width", None, False),
                    ("ribbon.length", "Size", "Length", "unit cells", False),
                    ("ribbon.saturated", "Structure", "Hydrogen-terminated edges", None, False)],
    "nano.wire": [("wire.direction", "Shape", "Axis [u v w]", None, False),
                  ("wire.radius", "Shape", "Radius", "Å", False),
                  ("wire.length", "Size", "Length", "axis periods", False)],
    "nano.wulff": [("wulff.element", "Structure", "Element", None, False),
                   ("wulff.structure", "Structure", "Lattice", None, False),
                   ("wulff.e100", "Surface energies", "Facet {100}", "J/m²", False),
                   ("wulff.e110", "Surface energies", "Facet {110}", "J/m²", False),
                   ("wulff.e111", "Surface energies", "Facet {111}", "J/m²", False),
                   ("wulff.size", "Size", "Target size", "atoms", False),
                   ("wulff.lattice", "Structure", "Lattice constant", "Å", True)],
    "nano.cluster": [("cluster.element", "Structure", "Element", None, False),
                     ("cluster.shape", "Structure", "Shape", None, False),
                     ("cluster.shells", "Size", "Shells", None, False),
                     ("cluster.length", "Size", "Edge length", "atoms", False),
                     ("cluster.cutoff", "Size", "Corner cut", "layers", False),
                     ("cluster.p", "Size", "Facet width p", "atoms", False),
                     ("cluster.q", "Size", "Height q", "atoms", False),
                     ("cluster.r", "Size", "Re-entrance r", "layers", True),
                     ("cluster.lattice", "Structure", "Lattice constant", "Å", True)],
    "molecule.from_smiles": [("smiles.text", "Input", "SMILES", None, False),
                             ("smiles.hydrogens", "3D embedding", "Add hydrogens", None, False),
                             ("smiles.forcefield", "3D embedding", "Force field", None, False),
                             ("smiles.clean", "3D embedding", "MACE Clean", None, False),
                             ("seed", "3D embedding", "Seed", None, True)],
    "molecule.from_file": [("file.input", "Input", "File", None, False),
                           ("file.record", "Input", "Record", None, False),
                           ("file.coordinates", "Input", "Coordinates", None, False),
                           ("file.hydrogens", "3D embedding", "Add hydrogens", None, False),
                           ("file.forcefield", "3D embedding", "Force field", None, False),
                           ("file.clean", "3D embedding", "MACE Clean", None, False),
                           ("seed", "3D embedding", "Seed", None, True)],
    "molecule.embed": [("embed.hydrogens", "3D embedding", "Add hydrogens", None, False),
                       ("embed.forcefield", "3D embedding", "Force field", None, False),
                       ("embed.clean", "3D embedding", "MACE Clean", None, False),
                       ("embed.keep_stereo", "3D embedding", "Keep stereo", None, False),
                       ("seed", "3D embedding", "Seed", None, True)],
    "molecule.perceive": [("perceive.orders", "Bonds", "Bond orders", None, False),
                          ("perceive.charge", "Bonds", "Total charge", "e", True)],
    "molecule.depict": [("depict.format", "Output", "Format", None, False),
                        ("depict.size", "Output", "Size", "px", True)],
    "fragment.swap": [("swap.atoms", "Fragment", "Atoms", None, False),
                      ("swap.with", "New fragment", "From", None, False),
                      ("swap.group", "New fragment", "Group", None, False),
                      ("swap.smiles", "New fragment", "SMILES", None, False),
                      ("swap.clean", "Treatment", "MACE Clean", None, False),
                      ("seed", "Treatment", "Seed", None, True)],
    "fragment.attach": [("attach.atom", "Site", "Atom", None, False),
                        ("attach.with", "New fragment", "From", None, False),
                        ("attach.group", "New fragment", "Group", None, False),
                        ("attach.smiles", "New fragment", "SMILES", None, False),
                        ("attach.clean", "Treatment", "MACE Clean", None, False),
                        ("seed", "Treatment", "Seed", None, True)],
    "fragment.remove": [("remove.atoms", "Atoms", "Atoms to remove", None, False),
                        ("remove.cap", "Atoms", "Cap", None, False),
                        ("remove.clean", "Treatment", "MACE Clean", None, False)],
}
#: UX-BLD1 §1.2 (B10): the menu titles, Title Case ending in "…"
MENU = {"nano.tube": "Nanotube…", "nano.ribbon": "Nanoribbon…", "nano.wire": "Nanowire from Bulk…",
        "nano.wulff": "Wulff Nanoparticle…", "nano.cluster": "Cluster…",
        "molecule.from_smiles": "Molecule from SMILES…", "molecule.from_file": "Molecule from Molfile or SDF…",
        "molecule.embed": "Re-embed Molecule…", "molecule.perceive": "Perceive Bonds…",
        "molecule.depict": "2D Depiction and SMILES…", "fragment.swap": "Replace Fragment…",
        "fragment.attach": "Attach Group…", "fragment.remove": "Remove and Cap…"}
#: the kinds' own titles at the base (unchanged: MCP tool descriptions, ``mace build`` listings)
TITLES = {"nano.tube": "Nanotube", "nano.ribbon": "Nanoribbon", "nano.wire": "Nanowire from bulk",
          "nano.wulff": "Wulff nanoparticle", "nano.cluster": "Cluster (icosahedron, octahedron, decahedron)",
          "molecule.from_smiles": "Molecule from SMILES", "molecule.from_file": "Molecule from a molfile or SDF",
          "molecule.embed": "Re-embed molecule", "molecule.perceive": "Perceive bonds",
          "molecule.depict": "2D depiction and SMILES", "fragment.swap": "Replace fragment",
          "fragment.attach": "Attach group", "fragment.remove": "Remove and cap"}
#: UX-BLD1 §1.2: the choice texts of each list, in order
CHOICES = {"tube.kind": ["Armchair (n, n)", "Zigzag (n, 0)", "Chiral (n, m)"], "ribbon.edge": ["Zigzag", "Armchair"],
           "wulff.structure": ["fcc", "bcc", "sc"], "cluster.shape": ["Icosahedron", "Octahedron", "Decahedron"],
           "smiles.forcefield": ["MMFF94", "UFF", "None"], "file.coordinates": ["Auto", "Keep the file's", "Embed new"],
           "depict.format": ["SVG drawing", "SMILES", "Molfile"], "swap.with": ["Library group", "SMILES"],
           "attach.with": ["Library group", "SMILES"], "remove.cap": ["Hydrogen", "None"]}
#: the step-0 snapshot of the base's keys, defaults and ranges (see the module docstring)
BASE_SPECS_SHA256 = "50ccfbf5af1555081370dca426a36207aab90de21bc930610380e697afa06ce8"
SNAPSHOT_FIELDS = ("type", "default", "choices", "constraints", "visible_when", "required", "check_fn", "choices_fn",
                   "depends_on", "record", "scope")


class _State:
    test_hooks = False

    def __init__(self, root):
        self.root = root


class _Handler:
    """What ``builder_routes._form`` reads of a request handler: its state and its JSON answer."""

    def __init__(self, root):
        self.state = _State(root)

    def _json(self, obj, status=200):
        assert status == 200, obj
        return json.loads(json.dumps(obj))


def form(tmp_path, kind_id, values=None):
    from mace.gui import builder_routes
    return builder_routes._form(_Handler(tmp_path), kind_id, {"values": values or {}})


def test_keys_defaults_and_ranges_are_the_bases():
    snap = {kid: {s.key: {x: s.to_dict()[x] for x in SNAPSHOT_FIELDS} for s in k.params} for kid, k in KINDS.items()}
    snap["<seed>"] = {"seed": {x: COMMON_SPECS["seed"].to_dict()[x] for x in SNAPSHOT_FIELDS}}
    text = json.dumps(snap, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(text.encode()).hexdigest() == BASE_SPECS_SHA256


def test_menu_titles_and_the_kinds_own_titles():
    assert set(KINDS) == set(MENU) == set(TABLE)
    for kid, k in KINDS.items():
        assert k.placement.menu_title == MENU[kid]
        assert k.title == TITLES[kid]
        words = MENU[kid][:-1].split()
        # Title Case (B10): every word capitalized but the short joining words; a token such as "2D" or "SMILES" as is
        assert all(w[0].isupper() or w[0].isdigit() or w in ("from", "and", "or") for w in words), MENU[kid]


@pytest.mark.parametrize("kind_id", sorted(TABLE))
def test_the_form_has_the_contracts_sections_labels_units_and_tiers(tmp_path, kind_id):
    f = form(tmp_path, kind_id)
    secs = {s["id"]: s["label"] for s in f["sections"]}
    assert "expert" not in secs, f["sections"]                          # every Advanced row has its section
    got = [(x["key"], secs.get(x["section"], ""), x["label"], x["units"], x["advanced"]) for x in f["fields"]]
    assert got == TABLE[kind_id]
    for x in f["fields"]:
        # a label and a help without the key; no bare "Not set" under a field (B8): only "Not set: <what>"
        for text in (x["label"], x["help"]):
            assert "." not in x["key"] or x["key"] not in text, (x["key"], text)     # the common "seed" is a word
        line = x["default"]["line"]
        assert line != "Not set", x["key"]
        if x["key"] in CHOICES:
            assert [c["label"] for c in x["choices"]] == CHOICES[x["key"]]
    nums = [x for x in f["fields"] if x["type"] in ("int", "float")]
    for x in nums:
        # a dimensioned number carries its unit, a count what it counts; the chiral indices, shells and the
        # record number are pure numbers (§1.2: no unit in the table)
        if x["key"] not in ("tube.n", "tube.m", "cluster.shells", "file.record", "ribbon.width"):
            assert x["units"], x["key"]


def test_the_seed_is_the_last_advanced_row_of_the_treatment_section(tmp_path):
    for kid in ("molecule.from_smiles", "molecule.embed", "fragment.swap", "fragment.attach"):
        fields = form(tmp_path, kid)["fields"]
        assert fields[-1]["key"] == "seed" and fields[-1]["advanced"]
        assert fields[-1]["section"] == fields[-2]["section"]
        assert fields[-1]["default"]["line"] == "Not set: random"
    # the registry's own seed spec is unchanged (the form only places it)
    assert (COMMON_SPECS["seed"].section, COMMON_SPECS["seed"].advanced) == ("", False)


def test_presets_choice_titles_and_not_set_lines(tmp_path):
    wire = {x["key"]: x for x in form(tmp_path, "nano.wire")["fields"]}
    assert wire["wire.direction"]["presets"] == [[0, 0, 1], [1, 1, 0], [1, 1, 1]]
    wulff = {x["key"]: x for x in form(tmp_path, "nano.wulff")["fields"]}
    assert [(c["label"], c.get("title")) for c in wulff["wulff.structure"]["choices"]] == [
        ("fcc", "Face-centered cubic"), ("bcc", "Body-centered cubic"), ("sc", "Simple cubic")]
    assert wulff["wulff.lattice"]["default"]["line"] == "Not set: ASE's reference value for the element"
    perceive = {x["key"]: x for x in form(tmp_path, "molecule.perceive")["fields"]}
    assert perceive["perceive.charge"]["default"]["line"] == "Not set: the structure's charge"


def test_the_lattice_constant_names_ases_value_for_the_element(tmp_path):
    pytest.importorskip("ase")
    au = {x["key"]: x for x in form(tmp_path, "nano.wulff", {"wulff.element": ["Au"]})["fields"]}
    assert au["wulff.lattice"]["default"]["line"] == "Not set: ASE's reference, 4.08 Å for Au"      # reference_states[79]
    # the line follows the element and the lattice: a change to either asks for the form again
    assert {"wulff.element", "wulff.structure"} <= set(au["wulff.lattice"]["refresh_on"])
    # Fe's reference is bcc: with fcc the kind refuses, so the general line; with bcc ASE's 2.87 Å
    fe = {x["key"]: x for x in form(tmp_path, "nano.wulff", {"wulff.element": ["Fe"]})["fields"]}
    assert fe["wulff.lattice"]["default"]["line"] == "Not set: ASE's reference value for the element"
    fe = {x["key"]: x for x in form(tmp_path, "nano.wulff", {"wulff.element": ["Fe"], "wulff.structure": "bcc"})["fields"]}
    assert fe["wulff.lattice"]["default"]["line"] == "Not set: ASE's reference, 2.87 Å for Fe"      # reference_states[26]
    cl = {x["key"]: x for x in form(tmp_path, "nano.cluster", {"cluster.element": ["Au"]})["fields"]}
    assert cl["cluster.lattice"]["default"]["line"] == "Not set: ASE's reference, 4.08 Å for Au"
    assert "cluster.element" in cl["cluster.lattice"]["refresh_on"]
    # a value given: no Not set line at all
    given = {x["key"]: x for x in form(tmp_path, "nano.wulff", {"wulff.element": ["Au"], "wulff.lattice": 4.0})["fields"]}
    assert not given["wulff.lattice"]["default"]["line"].startswith("Not set")


def test_the_form_answers_the_atom_numbers_it_was_sent(tmp_path):
    f = form(tmp_path, "fragment.attach", {"attach.atom": [14]})
    assert f["values"]["attach.atom"] == [14]                          # the dialog's 14 (not 15, issue 17)
    f = form(tmp_path, "fragment.remove", {"remove.atoms": [1, 2, 5]})
    assert f["values"]["remove.atoms"] == [1, 2, 5]
    # a number the GUI parse refuses (atoms start at 1) is not shown one higher
    assert "remove.atoms" not in form(tmp_path, "fragment.remove", {"remove.atoms": [0]})["values"]


def _record(kind, params, options):
    recipe = {"kind": kind, "params": params, "inputs": [], "components": {}}
    return BuildRecord(tool="mace", recipe=canonical_json(recipe), provenance=(("options", canonical_json(options)),))


def test_display_rows_show_parameters_one_per_row_and_atoms_from_1():
    from mace.builder import record as R
    params = {"attach.atom": [13], "attach.with": "library", "attach.group": "methyl", "attach.clean": True}
    options = {"attach.atom": {"value": [13], "origin": "user", "note": ""},
               "attach.with": {"value": "library", "origin": "manual", "note": ""},
               "attach.clean": {"value": True, "origin": "manual", "note": ""}}
    rows = R.display_rows(_record("fragment.attach", params, options))
    assert ("Atom", "14") in rows                                       # stored 13, shown from 1 (M17)
    assert ("From", "Library group") in rows and ("Group", "methyl") in rows and ("MACE Clean", "Yes") in rows
    assert ("Options", "Atom 14") in rows
    assert not [r for r in rows if r[0] == "Parameters"]
    tube = R.display_rows(_record("nano.tube", {"tube.bond": 1.42, "tube.element": ["C"], "tube.kind": "armchair",
                                                "tube.length": 2, "tube.n": 6},
                                  {"tube.length": {"value": 2, "origin": "user", "note": ""}}))
    labels = [r[0] for r in tube]
    # the kind's order (Element, Type, n, Length, Bond length), labels with their units
    assert labels[2:7] == ["Element", "Type", "n", "Length (unit cells)", "Bond length (Å)"]
    assert dict(tube)["Type"] == "Armchair (n, n)" and dict(tube)["Bond length (Å)"] == "1.42"
    assert dict(tube)["Options"] == "Length (unit cells) 2"
    # a kind this MACE does not have: the stored values, as before
    other = R.display_rows(_record("test.nosuch", {"x.atoms": [0, 1]}, {}))
    assert ("Parameters", canonical_json({"x.atoms": [0, 1]})) in other
