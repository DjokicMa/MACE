"""The fragment kinds (BUILDER §15.4): replace a selected fragment, attach a group, remove atoms and cap
the cut bonds, on molecules and crystals alike.

``fragment.swap`` and ``fragment.attach`` embed the new fragment with RDKit (BSD-3-Clause, an optional
dependency the user installs), so they are pool kinds (BK14) with no estimate (BK15) and are grayed without
RDKit; ``fragment.remove`` needs ASE only and runs inline with a count estimate. The functions live in
``mace.builder.fragments``. Guarded (BK3): standard library, ``mace.core`` and ``mace.builder.base`` only;
the target strings resolve when they are called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec, field

#: BK107 / X1b-19: RDKit embedding and placement replay tolerance, Å (a design constant, round 17)
EMBED_TOL = 0.1
#: BK107 / X1b-19: MACE Clean replay tolerance, Å (a design constant, round 17)
CLEAN_TOL = 0.1

_FRAG = "mace.builder.fragments:"
_CATEGORY = "Build: Fragments"
_COMMON = dict(group="fragments", accepts=(0, 1, 2, 3), produces=(0, 1, 2, 3), calling="structure", panel=None)
_RDKIT = dict(components=("rdkit", "ase"), pool=True, seeded=True, replay="tolerance", replay_tol=EMBED_TOL,
              estimate=None)


def _new_fragment(prefix, what):
    """``<p>.with``, ``<p>.group`` and ``<p>.smiles``: a library group or a SMILES fragment."""
    return (
        OptionSpec(key=prefix + ".with", type="choice", default="library", choices=("library", "smiles"),
                   choice_labels=("Library group", "SMILES"), scope="builder", section="new_fragment", label="From",
                   help="A group from MACE's fragment library or a SMILES fragment"),
        OptionSpec(key=prefix + ".group", type="dynamic_choice", default=None, required=True, scope="builder",
                   choices_fn=_FRAG + "library_choices", visible_when=field(prefix + ".with").eq("library"),
                   section="new_fragment", label="Group", help="A group of MACE's fragment library (one attachment point)"),
        OptionSpec(key=prefix + ".smiles", type="text", default=None, required=True, scope="builder",
                   constraints=Constraints(max_length=2000, syntax="smiles"),
                   visible_when=field(prefix + ".with").eq("smiles"),
                   section="new_fragment", label="SMILES", help=what),
    )


def _clean(prefix):
    return OptionSpec(key=prefix + ".clean", type="bool", default=True, scope="builder", section="treatment",
                      label="MACE Clean",
                      help="Run MACE's Clean (the spring pre-relaxation, symmetry not kept) after the change")


KINDS = (
    BuilderKind(
        id="fragment.swap", title="Replace fragment", fn=_FRAG + "swap",
        placement=Placement(_CATEGORY, order=10, when="selection", menu_title="Replace Fragment…"), **_COMMON,
        **_RDKIT,
        params=(
            OptionSpec(key="swap.atoms", type="atoms", default=None, required=True, scope="builder",
                       constraints=Constraints(min_items=1), check_fn=_FRAG + "check_swap", section="fragment",
                       label="Atoms", help="The atoms of the fragment to replace (the selection)"),
        ) + _new_fragment("swap", "The new fragment as SMILES, one attachment point [*] per cut bond")
        + (_clean("swap"),),
    ),
    BuilderKind(
        id="fragment.attach", title="Attach group", fn=_FRAG + "attach",
        placement=Placement(_CATEGORY, order=20, when="selection", menu_title="Attach Group…"), **_COMMON,
        **_RDKIT,
        params=(
            OptionSpec(key="attach.atom", type="atoms", default=None, required=True, scope="builder",
                       constraints=Constraints(max_items=1), check_fn=_FRAG + "check_attach", section="site",
                       label="Atom", help="A hydrogen to replace, or another atom that gains the group"),
        ) + _new_fragment("attach", "The group as SMILES with exactly one attachment point [*]")
        + (_clean("attach"),),
    ),
    BuilderKind(
        id="fragment.remove", title="Remove and cap", fn=_FRAG + "remove", estimate=_FRAG + "remove_estimate",
        components=("ase",), pool=False, seeded=False, replay="tolerance", replay_tol=CLEAN_TOL,
        placement=Placement(_CATEGORY, order=30, when="selection", menu_title="Remove and Cap…"), **_COMMON,
        params=(
            OptionSpec(key="remove.atoms", type="atoms", default=None, required=True, scope="builder",
                       constraints=Constraints(min_items=1), check_fn=_FRAG + "check_remove", section="atoms",
                       label="Atoms to remove", help="The atoms to remove (the selection)"),
            OptionSpec(key="remove.cap", type="choice", default="H", choices=("H", "none"),
                       choice_labels=("Hydrogen", "None"), scope="builder", section="atoms", label="Cap",
                       help="Put a hydrogen on each atom that loses a bond, or only delete"),
            _clean("remove"),
        ),
    ),
)
