"""Adapter for tests/data/listed_changes/UX-2-qe-scf-cycles-force-tier.json (UX-2 §2; MARCUS_RULINGS round 52
Q3 (b), Q4 (a)).

`qe_written(text, kind, tier)` resolves QE's default of the setting the pw.x key ``text`` writes, for a base kind
and an SCF or optimization tier, and returns the value as the writer prints it (``mace/codes/qe/write.py``:
``electron_maxstep`` as ``str(int(...))``, ``forc_conv_thr`` through ``_fmt_float`` after the eV/Å -> Ry/bohr
conversion). ``tests/test_codes_qe_write.py::test_q3_cycles_and_q4_tight_forces_written`` checks the same values
in written inputs.
"""
from mace.codes import schema
from mace.codes.qe import write
from mace.core.selection import PartialSelection
from mace.core.units import BOHR_TO_ANGSTROM, RY_TO_EV

#: pw.x key -> (spec key, the writer's text of the canonical value)
_WRITTEN = {
    "electron_maxstep": ("scf.max_cycles", lambda v: str(int(v))),
    "forc_conv_thr": ("opt.grad_rms_tol", lambda v: write._fmt_float(v / RY_TO_EV * BOHR_TO_ANGSTROM)),
}


def qe_written(text, kind, tier):
    key, shown = _WRITTEN[text.strip()]
    sel = PartialSelection(code="qe", calc_type=kind, extra={"method_class": "dft"})
    spec = next(s for s in schema.specs_for(sel) if s.key == key)
    r = schema.resolve_default(spec, code="qe", selection=sel, tier=tier)
    return {"value": shown(r.value), "origin": r.origin, "note": r.note}
