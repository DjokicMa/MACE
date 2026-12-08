"""The secondary-structure report of a protein (``bio.secondary``): helices, strands and coil of each chain from the
backbone's hydrogen bonds (Kabsch and Sander's method, computed in ``mace.builder.bio_ss``). A report kind: it
builds nothing, and the 3D view's protein cartoon draws from the same result.

The source needs chain, residue and atom names (BK110: a PDB or mmCIF file, a fetched or built protein); one without
them is refused with R-bio-1. Guarded (BK3): standard library, ``mace.core`` and ``mace.builder.base`` only; the
target strings resolve when they are called (BK18).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec

_SS = "mace.builder.bio_ss:"


def _shortest(key, default, what):
    return OptionSpec(key=key, type="int", default=default, units="residues", scope="builder", section="segments",
                      constraints=Constraints(min=1, max=10), advanced=True, label=f"Shortest {what}",
                      help=f"A {what} of fewer residues is reported and drawn as coil")


KINDS = (
    BuilderKind(
        id="bio.secondary", title="Secondary structure", group="bio", fn=_SS + "secondary",
        estimate=_SS + "secondary_estimate", accepts=(0, 3), produces=(), pool=False, replay="exact",
        placement=Placement("Build: Biomolecules", order=70, when="structure", menu_title="Secondary Structure…"),
        params=(
            _shortest("secondary.min_helix", 3, "helix"),
            _shortest("secondary.min_strand", 2, "strand"),
        ),
    ),
)
