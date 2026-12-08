"""Adapter for tests/data/listed_changes/LMP-SET1-opt-convergence.json (MARCUS_RULINGS round 70 Q6a).

`opt_flow(text, *rest)` walks a LAMMPS OPT setup in process (``schema.ask`` with LAMMPS's layout, 3D, no structure):
the defaults gate "n", every Advanced gate Enter, ``text`` typed at the first question on the force tolerance
(the Convergence list, or before LMP-SET1 the free "Force tolerance" row), then ``rest`` at the questions that follow
on the tolerances (Custom…'s force and energy rows, or before the free "Energy tolerance" row), Enter elsewhere. It
returns that first question's prompt and the resolved ``min.force_tol`` and ``min.energy_tol`` (what the writer
writes as ``minimize <etol> <ftol> ...``).
"""
import re

from mace import codes
from mace.codes import schema
from mace.core.selection import PartialSelection

#: the questions on the tolerances: the Convergence list and the two keys it asks under Custom…
_TOL = re.compile(r"(convergence \(0-4\)|[Ff]orce tolerance \(eV/Å\)|[Ee]nergy tolerance) \[")


def opt_flow(text, *rest):
    sel = PartialSelection(code="lammps", calc_type="OPT", dimensionality=3, extra={"method_class": "forcefield"})
    specs = schema.specs_for(sel)
    answers = [text, *rest]
    asked = []

    def read(prompt):
        if re.search(r"keep these default settings\? \[Y/n\] $", prompt):
            return "n"
        if _TOL.search(prompt):
            asked.append(prompt)
            return answers.pop(0) if answers else ""
        return ""
    typed = schema.ask(specs, sel, label="LAMMPS", read=read, write=lambda line: None,
                       layout=codes.get("lammps").prompt_layout(sel))
    resolved, _ = schema.validate_with_origins(specs, typed, sel, source="plan")
    return {"prompt": asked[0] if asked else None, "min.force_tol": resolved["min.force_tol"].value,
            "min.energy_tol": resolved["min.energy_tol"].value}
